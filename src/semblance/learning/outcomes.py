import json
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cache
from math import exp, log, log1p
from sys import maxsize

from .._backend import _Owner
from .._snapshot import _check as _check_snapshot
from .._snapshot import _Reader, _Writer
from .._validation import _MAX_COUNT, _choices, _memory_limit, _name, _ordered


@dataclass(frozen=True)
class Forecast:
    """Choice probabilities and separate, smoothed estimates of past consequences.

    The latest choice's feedback stays separate until another record in this context.
    """

    probabilities: dict[str, float]
    observations: int
    evidence: dict[str, float]
    expected: dict[str, float | None]
    previous: str | None
    feedback: float | None

    @property
    def entropy(self) -> float:
        """Predictive entropy in nats."""
        return -sum(p * log(p) for p in self.probabilities.values() if p)


@dataclass(slots=True)
class _Trace:
    count: int = 0
    when: int = 0
    transitions: dict[str, int] = field(default_factory=dict)
    support: float = 0.0
    gain: float = 0.0
    losses: float = 0.0
    harm: float = 0.0
    latest: float | None = None

    def update(self, value, retention):
        self.support = self.support * retention + 1
        self.gain = self.gain * retention + (value if value > 0 else 0)
        self.losses = self.losses * retention + (value < 0)
        self.harm = self.harm * retention - (value if value < 0 else 0)
        self.latest = value

    def history(self):
        last = self.latest or 0.0
        denominator = 1 + self.support
        return (
            self.gain / denominator,
            self.losses / denominator,
            self.harm / (1 + self.losses),
            last if last > 0 else 0.0,
            -last if last < 0 else 0.0,
        )


@cache
def _discounted_support():
    # Reproduce the update rounding to find the largest reachable support
    trace = _Trace()
    bounds = [0.0]
    while True:
        trace.update(0, _PARAMETERS[True][0])
        if trace.support == bounds[-1]:
            return tuple(bounds)
        bounds.append(trace.support)


def _max_support(count, decay):
    if not decay or count <= 0:
        return count
    bounds = _discounted_support()
    return bounds[min(count, len(bounds) - 1)]


@dataclass(slots=True)
class _Context:
    traces: dict[str, _Trace] = field(default_factory=dict)
    n: int = 0
    repeats: int = 0
    run: int = 0
    previous: str | None = None
    feedback: float | None = None
    token: int = 0

    def features(self, choice):
        trace = self.traces.get(choice)
        if trace is None:
            return (0.0,) * len(_PARAMETERS[False][1])
        repeat = choice == self.previous
        value = (self.feedback or 0.0) if repeat else 0.0
        # Softmax cancels the shared denominator of the smoothed transition rates
        return (
            log1p(trace.count),
            float(repeat),
            log(self.run) if repeat else 0.0,
            (self.repeats + 1) / (self.n + 1) if repeat else 0.0,
            1 / (1 + self.n - trace.when),
            log1p(self.traces[self.previous].transitions.get(choice, 0)),
            value if value > 0 else 0.0,
            -value if value < 0 else 0.0,
        ) + trace.history()

    def record(self, choice, value, token, retention):
        if self.previous is not None:
            prior = self.traces[self.previous]
            # Keep immediate feedback out of the trace until the next choice in this context
            if self.feedback is not None:
                prior.update(self.feedback, retention)
            row = prior.transitions
            row[choice] = row.get(choice, 0) + 1
        repeated = choice == self.previous
        self.repeats += repeated
        self.run = self.run + 1 if repeated else 1
        self.n += 1
        self.previous, self.feedback, self.token = choice, value, token
        trace = self.traces.get(choice)
        if trace is None:
            self.traces[choice] = trace = _Trace()
        trace.count += 1
        trace.when = self.n

    @classmethod
    def from_json(cls, values):
        if len(values) != len(cls.__slots__):
            raise ValueError("Incomplete context")
        state = cls(**values)
        for key, trace in state.traces.items():
            if len(trace) != len(_Trace.__slots__):
                raise ValueError("Incomplete trace")
            state.traces[key] = _Trace(**trace)
        return state

    def validate(self, choices, decay):
        if self.feedback is not None:
            _check(self.feedback)
        if (
            any(type(i) is not int for i in (self.n, self.run, self.repeats, self.token))
            or not 1 <= self.run <= self.repeats + 1 <= self.n <= self.token
            or self.traces[self.previous].when != self.n
            or self.run > self.traces[self.previous].transitions.get(self.previous, 0) + 1
        ):
            raise ValueError("Invalid choice history")
        incoming = {}
        visits = set()
        last_other = total = repeats = 0
        for key, trace in self.traces.items():
            incoming[key] = trace.count
            total += trace.count
            repeats += trace.transitions.get(key, 0)
            visits.add(trace.when)
            if key != self.previous and trace.when > last_other:
                last_other = trace.when
        if total != self.n or repeats != self.repeats or len(visits) != len(self.traces):
            raise ValueError("Invalid choice history")
        if self.run != self.n - last_other:
            raise ValueError("Invalid final run")
        for key, t in self.traces.items():
            if t.latest is not None:
                _check(t.latest)
                if not -t.harm <= t.latest <= t.gain:
                    raise ValueError("Invalid latest consequence")
                # The latest outcome keeps unit weight even when older evidence decays
                slack = 1e-12 if decay else 0
                loss = int(t.latest < 0)
                if (
                    t.losses < loss
                    or t.harm > (t.losses - loss) + max(-t.latest, 0) + slack
                    or t.gain > (t.support - 1) - (t.losses - loss) + max(t.latest, 0) + slack
                ):
                    raise ValueError("Inconsistent outcome evidence")
            outgoing = t.count - (key == self.previous)
            if (
                key not in choices
                or type(t.count) is not int
                or type(t.when) is not int
                or not 1 <= t.count <= t.when <= self.n
                or not 0 <= t.harm <= t.losses <= t.support <= _max_support(outgoing, decay)
                or not 0 <= t.gain <= t.support
                or (t.support != 0 if t.latest is None else t.support < 1)
                or (
                    not decay
                    and (
                        int(t.support) != t.support
                        or int(t.losses) != t.losses
                        or t.gain > t.support - t.losses
                    )
                )
            ):
                raise ValueError("Invalid evidence")
            for x in (t.harm, t.losses, t.support, t.gain):
                if type(x) not in (float, int):
                    raise ValueError("Invalid evidence")
            has_exit = key == self.previous
            for k, n in t.transitions.items():
                if type(n) is not int or not 1 <= n <= incoming[k]:
                    raise ValueError("Invalid transition")
                incoming[k] -= n
                outgoing -= n
                if self.traces[k].when > t.when:
                    has_exit = True
            if outgoing or not has_exit:
                raise ValueError("Invalid transition history")
        return visits


def _check(value):
    if type(value) not in (float, int) or not -1 <= value <= 1:
        raise ValueError("Expected a consequence in [-1, 1]")


def _snapshot_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field in outcome snapshot")
    return fields


_SNAPSHOT_DECODER = json.JSONDecoder(object_pairs_hook=_snapshot_fields)


class OutcomeLearner(_Owner):
    """Predict the next choice from records in the same context.

    The memory limit applies separately to contexts and pending feedback tokens.
    """

    choices = property(lambda self: self._choices)
    memory_limit = property(lambda self: self._limit)
    decay = property(lambda self: self._decay)

    def _configure(self, choices, limit, decay, *, legacy=False):
        _memory_limit(limit)
        if type(decay) is not bool:
            raise ValueError("Expected a boolean decay flag")
        self._choices = _choices(choices, legacy=legacy)
        self._limit = limit
        self._decay = decay

    def __init__(self, choices: Iterable[str], *, memory_limit: int = 32, decay: bool = False):
        self._configure(choices, memory_limit, decay)
        self._contexts: dict[str, _Context] = {}
        self._pending: dict[int, tuple[str, str]] = {}
        self._token = 0

    def __copy__(self):
        model = type(self).__new__(type(self))
        model._choices = self._choices
        model._limit = self._limit
        model._decay = self._decay
        model._token = self._token
        model._pending = self._pending.copy()
        model._contexts = {}
        for key, state in self._contexts.items():
            traces = {
                choice: replace(trace, transitions=trace.transitions.copy())
                for choice, trace in state.traces.items()
            }
            model._contexts[key] = replace(state, traces=traces)
        return model

    def __setstate__(self, state):
        # Python pickles through 0.9.1 stored the configuration under public names
        self._configure(
            state.pop("choices"), state.pop("memory_limit"), state.pop("decay"), legacy=True
        )
        self.__dict__.update(state)

    def _distribution(self, context, keys):
        state = self._contexts.get(context)
        # Only validated choices can have traces
        if keys is not self._choices:
            unique = set(keys)
            known = state and unique <= state.traces.keys()
            if len(unique) != len(keys) or not (known or unique.issubset(self._choices)):
                raise ValueError("Expected distinct available choices")
        if state is None or len(keys) == 1:
            return dict.fromkeys(keys, 1 / len(keys)), state
        weights = _PARAMETERS[self._decay][1]
        mass = {}
        # Match C++ summation order to preserve ties
        for key in keys:
            score = 0.0
            if key in state.traces:
                for weight, feature in zip(weights, state.features(key), strict=True):
                    score += weight * feature
            mass[key] = score
        peak = max(mass.values())
        total = 0.0
        for key in sorted(mass):
            mass[key] = exp(mass[key] - peak)
            total += mass[key]
        for key in mass:
            mass[key] /= total
        return mass, state

    def _context(self, context):
        # Older snapshots can contain blank or null-bearing keys
        if type(context) is not str or context not in self._contexts:
            _name(context, shared=True)

    def _available(self, context, available):
        self._context(context)
        if available is None:
            return self._choices
        _ordered(available)
        keys = tuple(available)
        for key in keys:
            _name(key, legacy=True)
        if not keys:
            raise ValueError("Expected named available choices")
        return keys

    def predict(self, context: str = "", available=None) -> Forecast:
        """Forecast the next choice among available options without updating this context."""
        keys = self._available(context, available)
        probabilities, state = self._distribution(context, keys)
        if state is None:
            return Forecast(
                probabilities,
                0,
                dict.fromkeys(probabilities, 0.0),
                dict.fromkeys(probabilities),
                None,
                None,
            )
        evidence, expected = {}, {}
        for key in probabilities:
            trace = state.traces.get(key)
            n = trace.support if trace else 0.0
            evidence[key] = n
            expected[key] = (trace.gain - trace.harm) / (1 + n) if n else None
        return Forecast(
            probabilities,
            state.n,
            evidence,
            expected,
            state.previous,
            state.feedback,
        )

    def record(self, choice: str, consequence: float | None = None, context: str = "") -> int:
        """Record a choice and return its token. Omit the consequence for delayed feedback."""
        self._validate_record(choice, consequence, context)
        self._commit(choice, consequence, context)
        if consequence is None:
            if len(self._pending) == self._limit:
                del self._pending[next(iter(self._pending))]
            self._pending[self._token] = context, choice
        return self._token

    def _validate_record(self, choice, consequence, context):
        self._context(context)
        if type(choice) is not str or choice not in self._choices or self._token >= _MAX_COUNT:
            raise ValueError("Invalid choice, context or observation count")
        if consequence is not None:
            _check(consequence)

    def _commit(self, choice, consequence, context):
        state = self._contexts.pop(context, None)
        if state is None:
            if len(self._contexts) == self._limit:
                self.forget(next(iter(self._contexts)))
            state = _Context()
        self._token += 1
        state.record(choice, consequence, self._token, _PARAMETERS[self._decay][0])
        self._contexts[context] = state

    def forget(self, context: str = "") -> bool:
        """Discard one context and its pending feedback. Return whether it existed."""
        self._context(context)
        if self._contexts.pop(context, None) is None:
            return False
        if self._pending:
            self._pending = {t: p for t, p in self._pending.items() if p[0] != context}
        return True

    def pending_feedback(self) -> tuple[tuple[int, str, str], ...]:
        """Return pending (token, context, choice) triples in recording order."""
        return tuple((token, *pair) for token, pair in self._pending.items())

    def resolve(self, token: int, consequence: float) -> None:
        """Apply a consequence in [-1, 1] once, before the token or its context expires."""
        _check(consequence)
        pending = self._pending.pop(token, None) if type(token) is int else None
        if pending is None:
            raise ValueError("Unknown, expired or already resolved feedback token")
        context, choice = pending
        state = self._contexts[context]
        if token == state.token:
            state.feedback = consequence
        else:
            state.traces[choice].update(consequence, _PARAMETERS[self._decay][0])

    def _revision(self):
        # Preserve gaps left by forgotten contexts to avoid reusing tokens
        states = self._contexts.values()
        latest = next(reversed(states)).token if states else 0
        if latest != self._token or (
            len(states) < self._limit and sum(s.n for s in states) != self._token
        ):
            return "SO02"
        return "SO01"

    def save(self) -> str:
        """Return a text snapshot. Use save_bytes() to exchange data with the SDK."""
        contexts = list(self._contexts.items())
        return self._encode(self._revision(), self._token, contexts, self._pending)

    def save_bytes(self) -> bytes:
        """Return the SDK's binary snapshot, including unresolved feedback."""
        out = _Writer(self._revision().encode())
        out.number(self._limit)
        out.append(self._decay)
        out.number(self._token)
        out.number(len(self._choices))
        for choice in self._choices:
            out.text(choice)
        out.number(len(self._contexts))
        for name, s in sorted(self._contexts.items()):
            out.text(name)
            out.text(s.previous)
            out.optional(s.feedback)
            for n in (s.n, s.repeats, s.run, s.token):
                out.number(n)
            out.number(len(s.traces))
            for key, trace in sorted(s.traces.items()):
                out.text(key)
                out.reals(trace.support, trace.gain, trace.losses, trace.harm)
                out.optional(trace.latest)
                out.number(trace.count)
                out.number(trace.when)
                out.number(len(trace.transitions))
                for target, count in sorted(trace.transitions.items()):
                    out.text(target)
                    out.number(count)
        out.number(len(self._pending))
        for token, (context, choice) in self._pending.items():
            out.number(token)
            out.text(context)
            out.text(choice)
        return out.finish()

    @classmethod
    def _from_binary(cls, data: bytes | memoryview) -> "OutcomeLearner":
        magic = b"SO02" if data[:4] == b"SO02" else b"SO01"
        reader = _Reader(data, magic)
        limit, decay, token = reader.number(maxsize), reader.flag(), reader.number(_MAX_COUNT)
        choices = [reader.text() for _ in reader.rows()]
        contexts = []
        for _ in reader.rows(limit):
            name = reader.text()
            state = _Context(
                previous=reader.text(),
                feedback=reader.optional(),
                n=reader.number(token),
                repeats=reader.number(token),
                run=reader.number(token),
                token=reader.number(token),
            )
            for _ in reader.rows(len(choices)):
                key = reader.text()
                _check_snapshot(key not in state.traces)
                support, gain, losses, harm = reader.reals(4)
                trace = _Trace(
                    support=support,
                    gain=gain,
                    losses=losses,
                    harm=harm,
                    latest=reader.optional(),
                    count=reader.number(token),
                    when=reader.number(token),
                )
                for _ in reader.rows(len(choices)):
                    target = reader.text()
                    _check_snapshot(target not in trace.transitions)
                    trace.transitions[target] = reader.number(token)
                state.traces[key] = trace
            contexts.append((name, state))
        pending = [
            (reader.number(token), [reader.text(), reader.text()]) for _ in reader.rows(limit)
        ]
        _check_snapshot(reader.pos == reader.end)
        # Restore eviction order from recording tokens because native maps sort by key
        contexts.sort(key=lambda item: item[1].token)
        return cls._restore((magic.decode(), choices, limit, decay, token, contexts, pending))

    def _encode(self, version, token, contexts, pending):
        return json.dumps(
            [
                version,
                self._choices,
                self._limit,
                self._decay,
                token,
                contexts,
                list(pending.items()),
            ],
            allow_nan=False,
            default=lambda state: {key: getattr(state, key) for key in state.__slots__},
            separators=(",", ":"),
        )

    @classmethod
    def restore(cls, data: str | bytes) -> "OutcomeLearner":
        """Restore a Python text save or a portable binary snapshot."""
        if isinstance(data, bytes) and data.startswith(b"SO"):
            return cls._from_binary(data)
        try:
            if isinstance(data, str):
                fields = _SNAPSHOT_DECODER.decode(data)
            else:
                fields = json.loads(data, object_pairs_hook=_snapshot_fields)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Invalid outcome snapshot") from exc
        return cls._restore(fields)

    @classmethod
    def _restore(cls, fields):
        try:
            version, choices, limit, decay, token, contexts, pending = fields
            if (
                not isinstance(choices, list)
                or not isinstance(contexts, list)
                or not isinstance(pending, list)
            ):
                raise ValueError("Invalid choices")
            model = cls.__new__(cls)
            model._configure(choices, limit, decay, legacy=True)
            model._contexts = {}
            model._pending = {}
            if (
                version not in ("SO01", "SO02")
                or type(token) is not int
                or not 0 <= token <= _MAX_COUNT
                or max(len(contexts), len(pending)) > limit
            ):
                raise ValueError("Invalid outcome snapshot")
            model._token = token
            prior = 0
            clocks = set()
            exact_visits = set()
            observations = 0
            for key, state in contexts:
                _name(key, shared=True, legacy=True)
                if not isinstance(state, _Context):
                    state = _Context.from_json(state)
                observations += state.n
                if (
                    key in model._contexts
                    or not prior < state.token <= token
                    or observations > state.token
                ):
                    raise ValueError("Invalid context")
                visits = state.validate(choices, decay)
                # Only an uninterrupted initial context has local visits equal to global tokens
                if state.n == state.token:
                    exact_visits = visits
                model._contexts[key] = state
                clocks.add(state.token)
                prior = state.token
            if version != model._revision():
                raise ValueError("Invalid clock")
            prior = 0
            unresolved = {}
            for t, pair in pending:
                if not isinstance(pair, list):
                    raise ValueError("Invalid pending observation")
                key, choice = pair
                s = model._contexts[key]
                if (
                    type(t) is not int
                    or not prior < t <= s.token
                    or choice not in s.traces
                    or (t == s.token and (choice != s.previous or s.feedback is not None))
                ):
                    raise ValueError("Invalid pending observation")
                if t < s.token:
                    trace = s.traces[choice]
                    count = unresolved.get((key, choice), 0) + 1
                    eligible = trace.count - (choice == s.previous) - count
                    if (
                        t in clocks
                        or (s.n == s.token and t != trace.when and t in exact_visits)
                        or (count == trace.count and t < trace.when)
                        or t > s.token - (s.n - trace.when)
                        or trace.support > _max_support(eligible, decay)
                    ):
                        raise ValueError("Observation already accounted for")
                    unresolved[key, choice] = count
                model._pending[t] = key, choice
                prior = t
            return model
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid outcome snapshot") from exc


# transfer-1 development fits in evaluation/results/learning.json, in _Context.features order
_PARAMETERS = (
    (
        1,
        (
            0.17184758155939212,
            -0.14927475934749204,
            0.5194286557293483,
            1.6962636230866002,
            -0.9790322903229131,
            0.610979352387606,
            1.2381885496664793,
            -1.274595596785029,
            -0.6507044551758255,
            -0.5541911479610147,
            -0.43359606787372995,
            1.121659888511695,
            0.1848091576377633,
        ),
    ),
    (
        0.95,
        (
            0.1630616153638624,
            -0.1419926375915346,
            0.518897133849362,
            1.698004559265882,
            -0.9809213261168395,
            0.610730629312782,
            1.2265031511421123,
            -1.2920426395650841,
            -0.5812205756760016,
            -0.5007525500580597,
            -0.55469281991803,
            1.1211539004480189,
            0.22029630965649333,
        ),
    ),
)
