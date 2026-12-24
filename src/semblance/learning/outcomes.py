import json
from dataclasses import dataclass, field
from math import exp, log, log1p, sumprod

from ..memory import _remember
from .preferences import _choices


@dataclass(frozen=True)
class Forecast:
    probabilities: dict[str, float]
    observations: int
    evidence: dict[str, float]
    expected: dict[str, float | None]
    previous: str | None
    feedback: float | None

    @property
    def entropy(self) -> float:
        """Predictive uncertainty in nats"""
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
        self.gain = self.gain * retention + max(value, 0)
        self.losses = self.losses * retention + (value < 0)
        self.harm = self.harm * retention + max(-value, 0)
        self.latest = value

    def history(self):
        last = self.latest or 0.0
        return (
            self.gain / (1 + self.support),
            self.losses / (1 + self.support),
            self.harm / (1 + self.losses),
            max(last, 0),
            max(-last, 0),
        )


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
            return (0.0,) * 13
        repeat = choice == self.previous
        value = (self.feedback or 0.0) if repeat else 0.0
        # The common denominator of the smoothed transition rate cancels in softmax
        return (
            log1p(trace.count),
            float(repeat),
            log(self.run) if repeat else 0.0,
            (self.repeats + 1) / (self.n + 1) if repeat else 0.0,
            1 / (1 + self.n - trace.when),
            log1p(self.traces[self.previous].transitions.get(choice, 0)),
            max(value, 0),
            max(-value, 0),
            *trace.history(),
        )

    def record(self, choice, value, token, retention):
        if self.previous is not None:
            prior = self.traces[self.previous]
            # Promote feedback only after it leaves the immediate channel
            if self.feedback is not None:
                prior.update(self.feedback, retention)
            row = prior.transitions
            row[choice] = row.get(choice, 0) + 1
        repeated = choice == self.previous
        self.repeats += repeated
        self.run = self.run + 1 if repeated else 1
        self.n += 1
        self.previous, self.feedback, self.token = choice, value, token
        if choice not in self.traces:
            self.traces[choice] = _Trace()
        trace = self.traces[choice]
        trace.count += 1
        trace.when = self.n

    def validate(self, choices):
        if self.feedback is not None:
            _check(self.feedback)
        if (
            any(type(i) is not int for i in (self.n, self.run, self.repeats, self.token))
            or not 1 <= self.run <= self.repeats + 1 <= self.n <= self.token
            or self.traces[self.previous].when != self.n
            or sum(t.count for t in self.traces.values()) != self.n
            or sum(t.transitions.get(k, 0) for k, t in self.traces.items()) != self.repeats
        ):
            raise ValueError("Invalid choice history")
        for key, t in self.traces.items():
            if t.latest is not None:
                _check(t.latest)
            if (
                key not in choices
                or type(t.count) is not int
                or type(t.when) is not int
                or not 1 <= t.count <= t.when <= self.n
                or any(
                    k not in self.traces or type(n) is not int or n < 1
                    for k, n in t.transitions.items()
                )
                or sum(t.transitions.values()) != t.count - (key == self.previous)
                or any(type(x) not in (float, int) for x in (t.harm, t.losses, t.support, t.gain))
                or not 0 <= t.harm <= t.losses <= t.support <= t.count - (key == self.previous)
                or not 0 <= t.gain <= t.support
                or (t.latest is None) != (t.support == 0)
            ):
                raise ValueError("Invalid evidence")


def _check(value):
    if type(value) not in (float, int) or not -1 <= value <= 1:
        raise ValueError("Expected a consequence in [-1, 1]")


class OutcomeLearner:
    """One actor. The limit caps distinct contexts and unresolved choices separately."""

    def __init__(self, choices, *, memory_limit=32, decay=False):
        if type(memory_limit) is not int or memory_limit < 1 or type(decay) is not bool:
            raise ValueError("Invalid memory limit or decay flag")
        self.choices = _choices(choices)
        self.memory_limit = memory_limit
        self.decay = decay
        self._contexts: dict[str, _Context] = {}
        self._pending: dict[int, tuple[str, str]] = {}
        self._token = 0

    def predict(self, context: str = "", available=None) -> Forecast:
        if not isinstance(context, str):
            raise ValueError("Expected a named context")
        keys = self.choices if available is None else tuple(available)
        if available is not None and (
            not keys or any(k not in self.choices for k in keys) or len(set(keys)) != len(keys)
        ):
            raise ValueError("Expected distinct available choices")
        state = self._contexts.get(context) or _Context()
        weights = _PARAMETERS[self.decay][1]
        logits = [sumprod(weights, state.features(k)) for k in keys]
        peak = max(logits)
        mass = [exp(v - peak) for v in logits]
        total = sum(mass)
        evidence, expected = {}, {}
        for key in keys:
            trace = state.traces.get(key)
            n = trace.support if trace else 0.0
            evidence[key] = n
            expected[key] = (trace.gain - trace.harm) / (1 + n) if n else None
        return Forecast(
            dict(zip(keys, (w / total for w in mass), strict=True)),
            state.n,
            evidence,
            expected,
            state.previous,
            state.feedback,
        )

    def record(self, choice: str, consequence: float | None = None, context: str = "") -> int:
        """Return a token for later resolution if the consequence is unknown."""
        if choice not in self.choices or not isinstance(context, str) or self._token >= 2**53 - 1:
            raise ValueError("Invalid choice, context or observation count")
        if consequence is not None:
            _check(consequence)
        state = self._contexts.get(context)
        if state is None:
            if len(self._contexts) == self.memory_limit:
                oldest = next(iter(self._contexts))
                self._pending = {t: p for t, p in self._pending.items() if p[0] != oldest}
            state = _Context()
        self._token += 1
        state.record(choice, consequence, self._token, _PARAMETERS[self.decay][0])
        _remember(self._contexts, context, state, self.memory_limit)
        if consequence is None:
            _remember(self._pending, self._token, (context, choice), self.memory_limit)
        return self._token

    def resolve(self, token: int, consequence: float) -> None:
        _check(consequence)
        if type(token) is not int or token not in self._pending:
            raise ValueError("Unknown, expired or completed observation")
        context, choice = self._pending.pop(token)
        state = self._contexts[context]
        if token == state.token:
            state.feedback = consequence
        else:
            state.traces[choice].update(consequence, _PARAMETERS[self.decay][0])

    def save(self) -> str:
        return json.dumps(
            [
                "SO01",
                self.choices,
                self.memory_limit,
                self.decay,
                self._token,
                list(self._contexts.items()),
                list(self._pending.items()),
            ],
            allow_nan=False,
            default=lambda state: {key: getattr(state, key) for key in state.__slots__},
            separators=(",", ":"),
        )

    @classmethod
    def restore(cls, data: str):
        try:
            version, choices, limit, decay, token, contexts, pending = json.loads(data)
            if (
                not isinstance(choices, list)
                or not isinstance(contexts, list)
                or not isinstance(pending, list)
            ):
                raise ValueError("Invalid choices")
            model = cls(choices, memory_limit=limit, decay=decay)
            if (
                version != "SO01"
                or type(token) is not int
                or not 0 <= token < 2**53
                or max(len(contexts), len(pending)) > limit
            ):
                raise ValueError("Invalid outcome snapshot")
            model._token = token
            prior = 0
            for key, values in contexts:
                state = _Context(**values)
                if (
                    not isinstance(key, str)
                    or key in model._contexts
                    or not prior < state.token <= token
                ):
                    raise ValueError("Invalid context")
                state.traces = {k: _Trace(**t) for k, t in state.traces.items()}
                state.validate(choices)
                model._contexts[key] = state
                prior = state.token
            if prior != token:
                raise ValueError("Invalid clock")
            prior = 0
            for t, (key, choice) in pending:
                s = model._contexts[key]
                if (
                    type(t) is not int
                    or not prior < t <= s.token
                    or choice not in s.traces
                    or (t < s.token and s.n == 1)
                    or (t == s.token and (choice != s.previous or s.feedback is not None))
                ):
                    raise ValueError("Invalid pending observation")
                model._pending[t] = key, choice
                prior = t
            return model
        except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid outcome snapshot") from exc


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
