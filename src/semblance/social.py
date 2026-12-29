import json
from dataclasses import KW_ONLY, dataclass
from math import ceil
from sys import float_info
from typing import NamedTuple

from .emotion import _unit
from .memory import _SOCIAL_STIMULUS, Experience, _remember
from .physiology import valid

_LIMIT = 64
_MAX_COUNT = 2**53 - 1


def _identifier(name, owner=None):
    if (
        type(name) is not str
        or not 1 <= len(name) <= 64
        or not name.isascii()
        or not name.isprintable()
        or not name.strip()
        or name == owner
    ):
        raise ValueError("Expected a distinct nonblank ID of up to 64 printable ASCII characters")


@dataclass(frozen=True, slots=True)
class Interaction:
    """Omit recipient_id for direct interactions. For witnessed events, name the recipient."""

    time_seconds: float
    event_id: str
    other_id: str
    _: KW_ONLY
    benefit: float | None = None
    reliability: float | None = None
    harm: float | None = None
    recipient_id: str | None = None
    weight: float = 1.0

    def __post_init__(self):
        _identifier(self.event_id)
        _identifier(self.other_id)
        if self.recipient_id is not None:
            _identifier(self.recipient_id, self.other_id)
        if (
            not valid(self.time_seconds, 0, float_info.max)
            or not valid(self.weight, 0, 1)
            or not self.weight
            or (self.benefit is not None and not valid(self.benefit, -1, 1))
            or (self.reliability is not None and not valid(self.reliability, 0, 1))
            or (self.harm is not None and not valid(self.harm, 0, 1))
        ):
            raise ValueError("Invalid interaction time, weight or evidence")


class _Evidence(NamedTuple):
    count: int = 0
    exposure: float = 0.0
    reliability: float = 0.0
    reliability_weight: float = 0.0
    benefit: float = 0.0
    benefit_weight: float = 0.0
    harm: float = 0.0
    harm_weight: float = 0.0

    def add(self, event):
        w = event.weight
        return _Evidence(
            self.count + 1,
            self.exposure + w,
            self.reliability + w * (event.reliability or 0),
            self.reliability_weight + (w if event.reliability is not None else 0),
            self.benefit + w * (event.benefit or 0),
            self.benefit_weight + (w if event.benefit is not None else 0),
            self.harm + w * (event.harm or 0),
            self.harm_weight + (w if event.harm is not None else 0),
        )

    @classmethod
    def restore(cls, row):
        if type(row) is not list or len(row) != 8:
            raise ValueError("Invalid evidence record")
        e = cls(*row)
        if (
            type(e.count) is not int
            or not 0 <= e.count <= _MAX_COUNT
            or not valid(e.exposure, 0, e.count)
            or bool(e.count) != bool(e.exposure)
            or not valid(e.reliability_weight, 0, e.exposure)
            or not valid(e.benefit_weight, 0, e.exposure)
            or not valid(e.harm_weight, 0, e.exposure)
            or not valid(e.reliability, 0, e.reliability_weight)
            or not valid(e.benefit, -e.benefit_weight, e.benefit_weight)
            or not valid(e.harm, 0, e.harm_weight)
        ):
            raise ValueError("Invalid relationship evidence")
        partial = None
        for w in (e.reliability_weight, e.benefit_weight, e.harm_weight):
            if w == 0 or w == e.exposure:
                continue
            # Partial reporting requires at least ceil(w) reports and one omission
            maximum = w + (e.count - ceil(w))
            rounding = e.count * e.exposure * float_info.epsilon if e.count > 2 else 0
            if w > e.count - 1 or e.exposure > maximum + rounding:
                raise ValueError("Inconsistent evidence weight")
            if e.count == 2:
                if partial is not None and w != partial and w + partial != e.exposure:
                    raise ValueError("Inconsistent observation weights")
                partial = w
        return e


@dataclass(frozen=True, slots=True)
class Relationship:
    other_id: str
    last_time: float | None = None
    direct: _Evidence = _Evidence()
    witnessed: _Evidence = _Evidence()
    last_witnessed_recipient: str | None = None

    @property
    def familiarity(self):
        mass = self.direct.exposure + self.witnessed.exposure
        return mass / (2 + mass)

    @property
    def trust(self):
        d, w = self.direct, self.witnessed
        mass = d.reliability_weight + w.reliability_weight
        return (2 * (d.reliability + w.reliability) - mass) / (2 + mass)

    @property
    def affinity(self):
        d, w = self.direct, self.witnessed
        return (d.benefit + w.benefit) / (2 + (d.benefit_weight + w.benefit_weight))

    @property
    def threat(self):
        d, w = self.direct, self.witnessed
        mass = d.harm_weight + w.harm_weight
        return (2 * (d.harm + w.harm) - mass) / (2 + mass)


def _capacity(limit):
    if type(limit) is not int or not 1 <= limit <= _LIMIT:
        raise ValueError("Expected a relationship limit from 1 to 64")
    return limit


CUES = {
    "alarm": (-1, -0.16, 0.20, 0.55, 0.7),
    "reassurance": (1, 0.12, -0.16, 0.0, 0.1),
    "ambiguity": (0, -0.04, 0.06, 0.10, 1.0),
}


def _save_relationships(owner, capacity, last, ids, people):
    _identifier(owner)
    rows = [
        [r.other_id, r.last_time, r.direct, r.witnessed, r.last_witnessed_recipient] for r in people
    ]
    return json.dumps(["SR01", owner, capacity, last, list(ids), rows], separators=(",", ":"))


class SocialMemory:
    __slots__ = (
        "limit",
        "_received",
        "_cues",
        "_social_load",
        "_social_time",
        "capacity",
        "people",
        "_events",
        "_last",
    )

    def __init__(self, limit, capacity):
        self.limit = limit
        self._received: dict[str, None] = {}
        self._cues: dict[str, tuple[float, float, float]] = {}
        self._social_load = 0.0
        self._social_time = None
        self.capacity = _capacity(capacity)
        self.people: dict[str, Relationship] = {}
        self._events: dict[str, None] = {}
        self._last = None

    def interact(self, event, owner):
        if type(event) is not Interaction:
            raise TypeError("Expected an Interaction")
        _identifier(owner)
        if owner in (event.other_id, event.recipient_id):
            raise ValueError("Omit the recipient for direct interactions with another person")
        if event.event_id in self._events:
            return False
        now = float(event.time_seconds)
        if self._last is not None and now < self._last:
            raise ValueError("Out of order interaction")
        other = event.other_id
        old = self.people.get(other) or Relationship(other)
        direct, witnessed = old.direct, old.witnessed
        if direct.count + witnessed.count >= _MAX_COUNT:
            raise ValueError("Observation count limit reached")
        if event.recipient_id is None:
            direct = direct.add(event)
        else:
            witnessed = witnessed.add(event)
        new = Relationship(
            other, now, direct, witnessed, event.recipient_id or old.last_witnessed_recipient
        )
        _remember(self.people, other, new, self.capacity)
        _remember(self._events, event.event_id, None, _LIMIT)
        self._last = now
        return True

    def save(self, owner):
        return _save_relationships(
            owner, self.capacity, self._last, self._events, self.people.values()
        )

    def restore(self, data, owner):
        _identifier(owner)
        self.restore_rows(json.loads(data), owner)

    def restore_rows(self, snapshot, owner):
        if type(snapshot) is not list or len(snapshot) != 6:
            raise ValueError("Invalid relationship snapshot")
        version, who, cap, last, ids, rows = snapshot
        if (
            version != "SR01"
            or who != owner
            or type(ids) is not list
            or len(ids) > _LIMIT
            or not (valid(last, 0, float_info.max) if ids else last is None)
            or type(rows) is not list
            or len(rows) > _capacity(cap)
            or len(rows) > len(ids)
        ):
            raise ValueError("Invalid relationship snapshot")
        if ids:
            _identifier(owner)
        events = {}
        for key in ids:
            _identifier(key)
            if key in events:
                raise ValueError("Duplicate interaction")
            events[key] = None
        people = {}
        previous = 0
        total = 0
        for row in rows:
            if type(row) is not list or len(row) != 5:
                raise ValueError("Invalid relationship record")
            other, when, direct, witnessed, recipient = row
            _identifier(other, owner)
            d, w = _Evidence.restore(direct), _Evidence.restore(witnessed)
            if w.count:
                _identifier(recipient, other)
            if (
                other in people
                or not valid(when, previous, last)
                or not 0 < d.count + w.count <= _MAX_COUNT
                or recipient == owner
                or (not w.count and recipient is not None)
            ):
                raise ValueError("Inconsistent relationship")
            total += d.count + w.count
            people[other] = Relationship(other, when, d, w, recipient)
            previous = when
        if len(ids) < _LIMIT and total > len(ids):
            raise ValueError("Inconsistent interaction history")
        if (len(rows) == cap or (0 < total == len(ids) < _LIMIT)) and previous != last:
            raise ValueError("Inconsistent last interaction")
        self.people, self.capacity, self._last, self._events = people, cap, last, events

    def seen(self, event_id):
        return event_id in self._received

    def interpret(self, signal, traits, before, recall, expectation):
        now = signal.time_seconds
        if signal.use_trust:
            _identifier(signal.source)
            if now < (self._last or 0):
                raise ValueError("Trust signal precedes relationship history")
        elapsed = now - self._social_time if self._social_time is not None else 0
        load = self._social_load * 0.5 ** (elapsed / 20)
        susceptibility = traits.social_susceptibility
        trust = conflict = 0.0
        cue, valence, arousal, danger, uncertainty = CUES[signal.expression]
        if recall:
            when, strength, balance = self._cues.get(signal.source, (now, 0, 0))
            decay = 0.5 ** ((now - when) / 120)
            strength, balance = strength * decay, balance * decay
            familiarity = strength / (2 + strength)
            agreement = cue * balance / (1 + strength)
            conflict = max(0.0, -agreement)
            if cue > 0:
                trust = max(0.0, agreement) * familiarity * traits.affiliation
            susceptibility = _unit(
                susceptibility * (1 + 0.3 * agreement - 0.12 * familiarity + 0.22 * trust)
            )
        if expectation and cue:
            susceptibility = _unit(susceptibility * (1 - 0.25 * cue * expectation.influence))
        if signal.use_trust and (source := self.people.get(signal.source)):
            susceptibility = _unit(susceptibility * (1 + source.trust))
        weight = signal.intensity * susceptibility * (1 - load)
        if weight < 0.01:
            return None, None, None
        valence *= 1 - max(0, before.valence if valence > 0 else -before.valence)
        if arousal < 0:
            arousal *= before.arousal
        event = Experience(
            now,
            "social " + signal.expression,
            valence,
            arousal,
            uncertainty=_unit(0.5 + weight * (uncertainty - 0.5 + 0.22 * conflict - 0.14 * trust)),
            control=0.5 + 0.12 * trust * weight,
            danger=danger * weight,
            weight=weight,
            signal=signal,
            stimulus=_SOCIAL_STIMULUS[signal.expression] * weight,
            external_prior=expectation,
            other_id=signal.source,
        )
        trace = None
        if recall:
            trace = (now, strength + signal.intensity, balance + cue * signal.intensity)
        return event, trace, load + weight

    def record(self, signal, trace, load):
        # Even a signal too weak to trigger a response consumes its ID
        _remember(self._received, signal.event_id, None, self.limit)
        if trace is not None:
            _remember(self._cues, signal.source, trace, min(64, self.limit or 64))
        if load is not None:
            self._social_load, self._social_time = load, signal.time_seconds
