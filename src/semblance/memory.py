from collections import deque
from dataclasses import dataclass
from sys import float_info

from ._snapshot import _MAX_COUNT, _finite, _memory_limit, _text
from .learning.expectations import Expectation
from .physiology import _valid_context, valid

_PLACE_LIMIT = 32
_DWELL_GAP = 3
_DWELL_HALF_LIFE = 25
_EXPOSURE_HALF_LIFE = 480
_PRESSURE_HALF_LIFE = 80
_TRACE_HALF_LIFE = 120

_SOCIAL_STIMULUS = {"alarm": 0.55, "ambiguity": 0.1, "reassurance": -0.25}


@dataclass(frozen=True)
class SocialSignal:
    """Reuse the event ID on retries to prevent duplicate reactions."""

    time_seconds: float
    event_id: str
    source: str
    recipient: str
    expression: str
    intensity: float
    use_trust: bool = False

    def __post_init__(self):
        if type(self.use_trust) is not bool:
            raise ValueError("Expected a boolean trust flag")
        if not all(_text(x) and x for x in (self.event_id, self.source, self.recipient)):
            raise ValueError("Missing social observation identity")
        if not isinstance(self.expression, str) or self.expression not in _SOCIAL_STIMULUS:
            raise ValueError("Unknown expression")
        if not valid(self.time_seconds, -float_info.max, float_info.max) or not valid(
            self.intensity, 0, 1
        ):
            raise ValueError("Invalid observation time or intensity")


@dataclass(frozen=True)
class Experience:
    """An event timestamped in simulation seconds.

    Supply a binary adverse_outcome or a signed consequence in [-1, 1]. Omit both
    for an unknown outcome. Experimental adaptation requires a printable ASCII
    label of 1 to 64 characters and increasing IDs from 1 through 2**53 - 1.
    Tagged events accept only binary or unknown outcomes. A new tagged event
    replaces pending feedback for the same label.
    """

    time_seconds: float
    label: str
    valence_delta: float
    arousal_delta: float
    adverse_outcome: bool | None = None
    control: float = 0.5
    uncertainty: float = 0.5
    danger: float = 0.0
    weight: float = 1.0
    signal: SocialSignal | None = None
    external_prior: Expectation | None = None
    stimulus: float | None = None
    consequence: float | None = None
    location: str = ""
    other_id: str = ""
    adaptation_id: int = 0

    def _cue(self):
        # Early Python saves kept the signal but omitted its signed stimulus
        if self.signal is not None:
            return _SOCIAL_STIMULUS[self.signal.expression] * self.weight
        return self.danger if self.stimulus is None else self.stimulus

    @property
    def memory_key(self):
        return self.label, self.location, self.other_id

    def __post_init__(self):
        if type(self.adaptation_id) is not int or not 0 <= self.adaptation_id <= _MAX_COUNT:
            raise ValueError("Invalid adaptation ID")
        if not _text(self.label) or not self.label:
            raise ValueError("Missing experience label")
        if not (
            _finite(self.time_seconds)
            and _finite(self.valence_delta)
            and _finite(self.arousal_delta)
        ):
            raise ValueError("Experience time and effects must be finite")
        if self.external_prior is not None and not isinstance(self.external_prior, Expectation):
            raise TypeError("Expected an Expectation")
        if self.signal is not None and not isinstance(self.signal, SocialSignal):
            raise TypeError("Expected a SocialSignal")
        if self.stimulus is not None and not valid(self.stimulus, -1, 1):
            raise ValueError("External stimulus must be between -1 and 1")
        if self.adverse_outcome is not None and type(self.adverse_outcome) is not bool:
            raise ValueError("An observed outcome must be true, false or unknown")
        if not _text(self.location) or not _text(self.other_id):
            raise ValueError("Location and other_id must be strings")
        if self.consequence is not None and (
            not valid(self.consequence, -1, 1) or self.adverse_outcome is not None
        ):
            raise ValueError("Supply either a signed consequence in [-1, 1] or a binary outcome")
        if not all(valid(x, 0, 1) for x in (self.control, self.uncertainty, self.danger)):
            raise ValueError("Control, uncertainty and danger must be between zero and one")
        if type(self.weight) not in (float, int) or not 0 < self.weight <= 1:
            raise ValueError("Experience weight must be positive and at most one")


def _remember(entries, key, value, limit):
    # Eviction and dwell time depend on insertion order
    entries.pop(key, None)
    if limit and len(entries) >= limit:
        del entries[next(iter(entries))]
    entries[key] = value


class Memory:
    def __init__(self, memory_limit):
        if memory_limit is not None:
            _memory_limit(memory_limit)
        self.events = deque(maxlen=memory_limit)
        self.experience_count = 0
        self._traces: dict[tuple[str, str, str], tuple[float, float, float, float, float]] = {}
        self._contexts = {}

    def context(self, key: str, now: float, demand: float) -> tuple[float, float]:
        """Return prior exposure without treating repeated polls as separate visits"""
        if (
            not _valid_context(key)
            or not _finite(now)
            or not valid(demand, 0, 1)
        ):
            raise ValueError("Invalid context observation")
        latest = next(reversed(self._contexts), None)
        if latest is not None and now < self._contexts[latest][0]:
            raise ValueError("Out of order context")
        when, exposure, pressure = self._contexts.get(key, (now, 0.0, 0.0))
        dt = now - when
        residual = pressure * 0.5 ** (dt / _PRESSURE_HALF_LIFE)
        gain = 1 / _DWELL_HALF_LIFE if dt <= _DWELL_GAP and latest == key else 0.0
        rate = gain + 1 / _EXPOSURE_HALF_LIFE
        equilibrium = gain / rate
        familiarity = equilibrium + (exposure - equilibrium) * 0.5 ** (dt * rate)
        _remember(
            self._contexts,
            key,
            (now, familiarity, max(residual, demand)),
            min(_PLACE_LIMIT, self.events.maxlen or _PLACE_LIMIT),
        )
        return familiarity, residual

    def recall(self, event: Experience) -> tuple[float, float, float, float]:
        when, count, impact, evidence, feeling = self._traces.get(
            event.memory_key, (event.time_seconds, 0.0, 0.0, 0.0, 0.0)
        )
        decay = 0.5 ** ((event.time_seconds - when) / _TRACE_HALF_LIFE)
        return count * decay, impact * decay, evidence * decay, feeling * decay

    def record(self, experience, trace=None, *, learning=False):
        count, impact, evidence, feeling = self.recall(experience) if trace is None else trace
        weight = experience.weight
        value = experience.consequence
        # Immediate and delayed feedback must leave the same trace for tagged cues
        if experience.adverse_outcome is not None and not experience.adaptation_id:
            value = None if learning else -float(experience.adverse_outcome)
        elif value is None and experience.valence_delta:
            feeling -= weight * max(-1.0, min(1.0, experience.valence_delta))
        if value is not None:
            impact -= weight * value
            evidence += weight
        trace = experience.time_seconds, count + weight, impact, evidence, feeling
        _remember(self._traces, experience.memory_key, trace, self.events.maxlen)
        self.events.append(experience)
        self.experience_count += 1
