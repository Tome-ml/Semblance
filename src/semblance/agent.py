from collections import deque
from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass
from sys import maxsize
from types import MappingProxyType

from ._backend import _Owner
from ._snapshot import _check, _Reader, _Writer
from ._validation import _memory_limit, _name, _number, _ordered
from .learning.outcomes import OutcomeLearner

type NamedValues = Mapping[str, float] | Iterable[tuple[str, float]]
type Bounds = Mapping[str, tuple[float, float]]


def _pairs(values):
    items = values.items() if isinstance(values, Mapping) else values
    if isinstance(items, (str, bytes, bytearray, memoryview)):
        raise TypeError("Supply a mapping or name and value pairs")
    pairs = []
    for name, value in items:
        _name(name)
        pairs.append((name, _number(value)))
    return pairs


def _sorted_values(values):
    pairs = _pairs(values)
    pairs.sort()
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate name")
    return result


def _bounds(bounds):
    result = {}
    if bounds is not None:
        if not isinstance(bounds, Mapping):
            raise TypeError("Supply a mapping of names to inclusive bounds")
        for name, interval in bounds.items():
            _ordered(interval)
            low, high = interval
            _name(name)
            result[name] = _number(low), _number(high)
    return result


@dataclass(frozen=True, slots=True, init=False)
class Observation:
    """An immutable copy of host data. Position uses the host's units."""

    label: str
    values: Mapping[str, float]
    position: float | None

    def __init__(self, label: str, values: NamedValues = (), position: float | None = None):
        _name(label)
        ordered = _sorted_values(values)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "values", MappingProxyType(ordered))
        object.__setattr__(self, "position", None if position is None else _number(position))

    def __reduce__(self):
        return Observation, (self.label, dict(self.values), self.position)


class Agent(_Owner):
    """Store host-defined values independently of retained observations.

    The agent owns a copy of any supplied learner. Resolve its tokens on that copy.
    """

    def __init__(
        self,
        initial: NamedValues = (),
        *,
        bounds: Bounds | None = None,
        learner: OutcomeLearner | None = None,
        memory_limit: int = 1,
    ):
        self._state = _sorted_values(initial)
        self._bounds = _bounds(bounds)
        for name, (low, high) in self._bounds.items():
            if not low <= self.get(name) <= high:
                raise ValueError("Initial value outside its bounds")
        self._events = deque(maxlen=_memory_limit(memory_limit))
        self._position = None
        if learner is not None and not isinstance(learner, OutcomeLearner):
            raise TypeError("Expected an OutcomeLearner")
        self._learner = None if learner is None else copy(learner)

    def __copy__(self):
        agent = type(self).__new__(type(self))
        agent._state = self._state.copy()
        agent._bounds = self._bounds.copy()
        agent._events = self._events.copy()
        agent._position = self._position
        agent._learner = copy(self._learner)
        return agent

    @property
    def learner(self) -> OutcomeLearner | None:
        return self._learner

    @property
    def latest(self) -> Observation | None:
        return self._events[-1] if self._events else None

    @property
    def memory_limit(self) -> int:
        return self._events.maxlen

    @property
    def position(self) -> float | None:
        """The last explicit position, even after an unpositioned observation."""
        return self._position

    def observe(self, event: Observation) -> None:
        """Remember an observation without changing named values or recording feedback."""
        if type(event) is not Observation:
            raise TypeError("Expected an Observation")
        if (
            event.position is not None
            and self._position is not None
            and event.position < self._position
        ):
            raise ValueError("Observation positions must be nondecreasing")
        self._events.append(event)
        if event.position is not None:
            self._position = event.position

    def recall(self, label: str | None = None) -> tuple[Observation, ...]:
        """Return retained observations in arrival order, optionally filtered by label."""
        if label is None:
            return tuple(self._events)
        _name(label)
        return tuple(event for event in self._events if event.label == label)

    def forget(self, label: str) -> int:
        """Remove matching observations without rewinding position or changing learning."""
        _name(label)
        count = len(self._events)
        self._events = deque(
            (e for e in self._events if e.label != label), maxlen=self.memory_limit
        )
        return count - len(self._events)

    def inspect(self) -> dict[str, float]:
        """Return a detached copy in name order."""
        return self._state.copy()

    def get(self, name: str) -> float:
        _name(name)
        if name not in self._state:
            raise ValueError("Unknown state dimension")
        return self._state[name]

    def set(self, name: str, value: float) -> None:
        self.update([(name, value)])

    def increment(self, name: str, delta: float) -> None:
        self.update(increments=[(name, delta)])

    def update(self, assignments: NamedValues = (), *, increments: NamedValues = ()) -> None:
        """Apply both sets of changes atomically. Each name may occur only once."""
        changes = {}
        for values, relative in ((assignments, False), (increments, True)):
            for name, value in _pairs(values):
                if name in changes:
                    raise ValueError("Duplicate state change")
                current = self._state.get(name)
                if current is None:
                    raise ValueError("Unknown state dimension")
                if relative:
                    value = _number(current + value)
                bounds = self._bounds.get(name)
                if bounds and not bounds[0] <= value <= bounds[1]:
                    raise ValueError("State value outside its bounds")
                changes[name] = value
        self._state.update(changes)

    def save(self) -> bytes:
        """Save retained observations and state, including the agent's own learner."""
        history = self.memory_limit != 1 or (not self._events and self._position is not None)
        out = _Writer(b"AG02" if history else b"AG01")
        out.number(len(self._state))
        for name, value in self._state.items():
            out.text(name)
            out.reals(value)
            bounds = self._bounds.get(name)
            out.append(bounds is not None)
            if bounds:
                out.reals(*bounds)
        if history:
            out.number(self.memory_limit)
            out.optional(self._position)
            out.number(len(self._events))
        else:
            out.append(bool(self._events))
        for event in self._events:
            out.text(event.label)
            if history:
                out.optional(event.position)
            else:
                out.optional(self._position)
                out.append(event.position is not None)
            out.number(len(event.values))
            for name, value in event.values.items():
                out.text(name)
                out.reals(value)
        out.append(self._learner is not None)
        if self._learner is not None:
            out.extend(self._learner.save_bytes())
        return out.finish()

    @classmethod
    def restore(cls, data: bytes) -> "Agent":
        """Resume a Python or C++ agent snapshot with the selected backend."""
        if not isinstance(data, bytes):
            raise TypeError("Agent.restore expects snapshot bytes")
        history = data.startswith(b"AG02")
        reader = _Reader(data, b"AG02" if history else b"AG01")
        initial, bounds = [], {}
        # A one-byte name needs its length, a double and a bounds flag
        for _ in reader.rows(minimum_size=18):
            name = reader.text()
            initial.append((name, reader.real()))
            if reader.flag():
                bounds[name] = reader.reals(2)
        limit = reader.number(maxsize) if history else 1
        agent = cls(initial, bounds=bounds, memory_limit=limit)
        cursor = reader.optional() if history else None
        events = reader.rows(limit, 18) if history else range(reader.flag())
        for _ in events:
            label, position = reader.text(), reader.optional()
            if not history:
                cursor = position
                if reader.flag():
                    _check(position is not None)
                else:
                    position = None
            values = ((reader.text(), reader.real()) for _ in reader.rows(minimum_size=17))
            agent.observe(Observation(label, values, position))
        if history and limit == 1:
            _check(not agent.latest and cursor is not None)
        if agent.position is not None:
            _check(cursor is not None and cursor >= agent.position)
        agent._position = cursor
        if reader.flag():
            agent._learner = OutcomeLearner._from_binary(memoryview(data)[reader.pos : reader.end])
        else:
            _check(reader.pos == reader.end)
        return agent
