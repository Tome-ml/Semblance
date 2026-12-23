from collections import deque
from dataclasses import dataclass
from math import isfinite

from .learning.expectations import Expectation


@dataclass(frozen=True)
class SocialSignal:
    """Use a stable event ID to prevent duplicate reactions"""

    time_seconds: float
    event_id: str
    source: str
    recipient: str
    expression: str
    intensity: float

    def __post_init__(self):
        if not all(isinstance(x, str) and x for x in (self.event_id, self.source, self.recipient)):
            raise ValueError("Missing social observation identity")
        if self.expression not in ("alarm", "reassurance", "ambiguity"):
            raise ValueError("Unknown expression")
        if not isfinite(self.time_seconds) or not 0 <= self.intensity <= 1:
            raise ValueError("Invalid observation time or intensity")


@dataclass(frozen=True)
class Experience:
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

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("Missing experience label")
        if not all(
            isfinite(x) for x in (self.time_seconds, self.valence_delta, self.arousal_delta)
        ):
            raise ValueError("Experience time and effects must be finite")
        if self.external_prior is not None and not isinstance(self.external_prior, Expectation):
            raise TypeError("Expected an Expectation")
        if self.signal is not None and not isinstance(self.signal, SocialSignal):
            raise TypeError("Expected a SocialSignal")
        if self.stimulus is not None and not -1 <= self.stimulus <= 1:
            raise ValueError("External stimulus must be between -1 and 1")
        if self.adverse_outcome is not None and type(self.adverse_outcome) is not bool:
            raise ValueError("An observed outcome must be true, false or unknown")
        if not all(0 <= x <= 1 for x in (self.control, self.uncertainty, self.danger)):
            raise ValueError("Control, uncertainty and danger must be between zero and one")
        if not 0 < self.weight <= 1:
            raise ValueError("Experience weight must be positive and at most one")


def _remember(entries, key, value, limit):
    # Eviction and dwell time depend on insertion order
    entries.pop(key, None)
    if limit and len(entries) >= limit:
        del entries[next(iter(entries))]
    entries[key] = value


class Memory:
    def __init__(self, memory_limit):
        if memory_limit is not None and memory_limit < 1:
            raise ValueError("memory_limit must be positive")
        self.events = deque(maxlen=memory_limit)
        self.experience_count = 0
        self._traces: dict[str, tuple[float, float, float]] = {}
        self._contexts = {}

    def context(self, key: str, now: float, demand: float) -> tuple[float, float]:
        """Return prior exposure without treating repeated polls as separate visits"""
        if (
            not isinstance(key, str)
            or not 0 < len(key) <= 64
            or not isfinite(now)
            or not 0 <= demand <= 1
        ):
            raise ValueError("Invalid context observation")
        latest = next(reversed(self._contexts), None)
        if latest is not None and now < self._contexts[latest][0]:
            raise ValueError("Out of order context")
        when, exposure, pressure = self._contexts.get(key, (now, 0.0, 0.0))
        dt = now - when
        residual = pressure * 0.5 ** (dt / 80)
        gain = 1 / 25 if dt <= 3 and latest == key else 0.0
        rate = gain + 1 / 480
        equilibrium = gain / rate
        familiarity = equilibrium + (exposure - equilibrium) * 0.5 ** (dt * rate)
        _remember(
            self._contexts,
            key,
            (now, familiarity, max(residual, demand)),
            min(32, self.events.maxlen or 32),
        )
        return familiarity, residual

    def recall(self, event: Experience) -> tuple[float, float]:
        when, count, impact = self._traces.get(event.label, (event.time_seconds, 0.0, 0.0))
        decay = 0.5 ** ((event.time_seconds - when) / 120.0)
        return count * decay, impact * decay

    def record(self, experience, trace=None):
        count, impact = self.recall(experience) if trace is None else trace
        weight = experience.weight
        valence = max(-1.0, min(1.0, experience.valence_delta))
        trace = experience.time_seconds, count + weight, impact - weight * valence
        _remember(self._traces, experience.label, trace, self.events.maxlen)
        self.events.append(experience)
        self.experience_count += 1
