"""Experimental, label-specific response to confirmed safety and harm."""

import json
from dataclasses import dataclass
from sys import float_info
from typing import NamedTuple

from ._snapshot import _MAX_COUNT, _identifier
from .memory import _remember
from .physiology import valid

_ADAPTATION_LIMIT = 32
_ADAPTATION_HALF_LIFE = 3600
_ADAPTATION_RATE = 0.25
_DANGER_ADJUSTMENT = 0.5


def _max_tendency(observations):
    # Full-weight outcomes in one direction with no elapsed time
    return 1 - (1 - _ADAPTATION_RATE) ** observations


@dataclass(frozen=True, slots=True)
class Adaptation:
    label: str
    observations: int
    pending_id: int | None
    tendency: float
    retention: float
    baseline: float
    effective: float
    enabled: bool

    @property
    def contribution(self):
        return self.effective - self.baseline


def _danger(danger, tendency):
    # Preserve a full-strength cue and at least half of any weaker cue
    return danger + _DANGER_ADJUSTMENT * (1 - danger) * tendency * (danger if tendency < 0 else 1.0)


class _Trace(NamedTuple):
    event_id: int
    time: float
    tendency: float
    observations: int
    pending: float
    learned_at: float | None = None

    def retention(self, now):
        if not self.observations:
            return 1.0
        start = self.time if self.learned_at is None else self.learned_at
        return 0.5 ** ((now - start) / _ADAPTATION_HALF_LIFE)


class _Adaptation:
    __slots__ = ("enabled", "last_id", "time", "traces", "origin")

    def __init__(self, enabled=True):
        self.origin: tuple[int, int] | None = None
        self.enabled = enabled
        self.last_id = 0
        self.time = 0.0
        self.traces = {}

    def check_time(self, now):
        if not valid(now, self.time, float_info.max):
            raise ValueError("Invalid or out-of-order adaptation time")

    def validate(self, event):
        _identifier(event.label)
        if (
            not self.enabled
            or event.adaptation_id <= self.last_id
            or event.signal is not None
            or event.consequence is not None
        ):
            raise ValueError(
                "Adaptation requires an enabled character, an increasing ID and a binary or unknown outcome without a social signal"
            )

    def apply(self, event):
        trace = self.traces.get(event.label)
        if trace is None:
            return event.danger
        return _danger(event.danger, trace.tendency * trace.retention(event.time_seconds))

    def inspect(self, label, now, danger):
        _identifier(label)
        self.check_time(now)
        if not valid(danger, 0, 1):
            raise ValueError("Expected danger in [0, 1]")
        trace = self.traces.get(label)
        retention = trace.retention(now) if trace else 1.0
        value = trace.tendency * retention if trace else 0.0
        return Adaptation(
            label,
            trace.observations if trace else 0,
            trace.event_id if trace and trace.pending else None,
            value,
            retention,
            danger,
            _danger(danger, value) if self.enabled else danger,
            self.enabled,
        )

    def record(self, label, event_id, now, weight, adverse):
        trace = self.traces.get(label)
        count = trace.observations if trace else 0
        if adverse is None:
            # Pending cues refresh eviction order without restarting recovery
            start = None
            if count:
                start = trace.time if trace.learned_at is None else trace.learned_at
            updated = _Trace(event_id, now, trace.tendency if trace else 0.0, count, weight, start)
        else:
            value = trace.tendency * trace.retention(now) if trace else 0.0
            value += (_ADAPTATION_RATE * weight) * ((1.0 if adverse else -1.0) - value)
            updated = _Trace(event_id, now, value, count + 1, 0.0)
        _remember(self.traces, label, updated, _ADAPTATION_LIMIT)
        self.time = now
        self.last_id = max(self.last_id, event_id)

    def resolve(self, event_id, now, adverse):
        self.check_time(now)
        if self.enabled and type(event_id) is int and type(adverse) is bool:
            for label, trace in self.traces.items():
                if trace.event_id == event_id and trace.pending:
                    self.record(label, event_id, now, trace.pending, adverse)
                    return
        raise ValueError(
            "Expected a pending adaptation ID and a boolean outcome on an enabled character"
        )

    def snapshot(self):
        return "SA01", self.enabled, self.last_id, self.time, tuple(self.traces.items())

    def save(self):
        return json.dumps(self.snapshot(), separators=(",", ":"), allow_nan=False)

    @classmethod
    def restore(cls, data):
        try:
            magic, enabled, last, clock, rows = json.loads(data)
            if (
                magic != "SA01"
                or type(enabled) is not bool
                or type(last) is not int
                or not 0 <= last <= _MAX_COUNT
                or not valid(clock, 0, float_info.max)
                or not isinstance(rows, list)
                or len(rows) > _ADAPTATION_LIMIT
            ):
                raise ValueError
            for row in rows:
                if not isinstance(row, list) or not isinstance(row[1], list):
                    raise ValueError
        except (ValueError, TypeError, IndexError, KeyError) as error:
            raise ValueError("Invalid adaptation snapshot") from error
        return cls.from_rows(enabled, last, clock, rows)

    @classmethod
    def from_rows(cls, enabled, last, clock, rows):
        try:
            state = cls(enabled)
            state.last_id, state.time = last, clock
            ids = set()
            previous = latest = 0
            if clock < 0 or (not last and clock):
                raise ValueError
            for label, fields in rows:
                _identifier(label)
                t = _Trace(*fields)
                n = t.observations
                if (
                    label in state.traces
                    or type(t.event_id) is not int
                    or t.event_id in ids
                    or not 1 <= t.event_id <= last
                    or not valid(t.time, previous, clock)
                    or type(n) is not int
                    or not valid(t.pending, 0, 1)
                    or not 0 <= n <= t.event_id - bool(t.pending)
                    or not (n or t.pending)
                    or (
                        t.learned_at is not None
                        and not (n and t.pending and valid(t.learned_at, 0, t.time))
                    )
                    or (t.pending and t.event_id <= latest)
                    or not valid(t.tendency, -1, 1)
                    or abs(t.tendency) > _max_tendency(n) + (1e-15 if n else 0)
                ):
                    raise ValueError
                previous = t.time
                latest = max(latest, t.event_id)
                ids.add(t.event_id)
                state.traces[label] = t
            # Each ID must cover all observations and pending cues up to that point
            total = 0
            for t in sorted(state.traces.values()):
                total += t.observations + bool(t.pending)
                if total > t.event_id:
                    raise ValueError
            if (len(rows) == _ADAPTATION_LIMIT or total == last) and (
                previous != clock or latest != last
            ):
                raise ValueError
            return state
        except (ValueError, TypeError, IndexError, RecursionError, KeyError) as error:
            raise ValueError("Invalid adaptation snapshot") from error
