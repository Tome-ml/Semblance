from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from sys import maxsize
from types import MappingProxyType

from ._snapshot import _check, _checksum, _finite, _Reader, _Writer
from .learning.outcomes import OutcomeLearner

type NamedValues = Mapping[str, float] | Iterable[tuple[str, float]]
type Bounds = Mapping[str, tuple[float, float]]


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


def _number(value):
    if not _finite(value):
        raise ValueError("Expected a finite value representable as a double")
    return float(value)


def _values(values):
    items = values.items() if isinstance(values, Mapping) else values
    if isinstance(items, (str, bytes)):
        raise TypeError("Supply a mapping or name and value pairs")
    result = {}
    for name, value in items:
        _identifier(name)
        if name in result:
            raise ValueError("Duplicate name")
        result[name] = _number(value)
    return result


def _bounds(bounds):
    result = {}
    if bounds is not None:
        if not isinstance(bounds, Mapping):
            raise TypeError("Supply a mapping of names to inclusive bounds")
        for name, (low, high) in bounds.items():
            _identifier(name)
            result[name] = _number(low), _number(high)
    return result


def _memory_limit(limit):
    if type(limit) is not int or not 1 <= limit <= maxsize:
        raise ValueError("Expected a positive observation limit")
    return limit


@dataclass(frozen=True, slots=True, init=False)
class Observation:
    """An immutable copy of host data. Position uses the host's units."""

    label: str
    values: Mapping[str, float]
    position: float | None

    def __init__(self, label: str, values: NamedValues = (), position: float | None = None):
        _identifier(label)
        ordered = dict(sorted(_values(values).items()))
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "values", MappingProxyType(ordered))
        object.__setattr__(self, "position", None if position is None else _number(position))

    def __reduce__(self):
        return Observation, (self.label, dict(self.values), self.position)


class Agent:
    """Own named state and optionally a private copy of an outcome learner."""

    def __init__(
        self,
        initial: NamedValues = (),
        *,
        bounds: Bounds | None = None,
        learner: OutcomeLearner | None = None,
        memory_limit: int = 1,
    ):
        self._state = dict(sorted(_values(initial).items()))
        self._bounds = _bounds(bounds)
        for name, (low, high) in self._bounds.items():
            if not low <= self.get(name) <= high:
                raise ValueError("Initial value outside its bounds")
        self._events = deque(maxlen=_memory_limit(memory_limit))
        self._position = None
        self._learner = None
        if learner is not None:
            if not isinstance(learner, OutcomeLearner):
                raise TypeError("Expected an OutcomeLearner")
            self._learner = OutcomeLearner.restore(learner.save())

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
        """Remember an observation without changing state or recording feedback."""
        if type(event) is not Observation:
            raise TypeError("Expected an Observation")
        if event.position is not None:
            if self._position is not None and event.position < self._position:
                raise ValueError("Observation positions must be nondecreasing")
            self._position = event.position
        self._events.append(event)

    def recall(self, label: str | None = None) -> tuple[Observation, ...]:
        """Return retained observations in arrival order, optionally filtered by label."""
        if label is None:
            return tuple(self._events)
        _identifier(label)
        return tuple(event for event in self._events if event.label == label)

    def forget(self, label: str) -> int:
        """Remove matching observations without rewinding position or changing learning."""
        _identifier(label)
        count = len(self._events)
        self._events = deque(
            (e for e in self._events if e.label != label), maxlen=self.memory_limit
        )
        return count - len(self._events)

    def inspect(self) -> dict[str, float]:
        """Return a detached copy in name order."""
        return self._state.copy()

    def get(self, name: str) -> float:
        _identifier(name)
        if name not in self._state:
            raise ValueError("Unknown state dimension")
        return self._state[name]

    def set(self, name: str, value: float) -> None:
        self.update([(name, value)])

    def increment(self, name: str, delta: float) -> None:
        self.update(increments=[(name, delta)])

    def update(self, assignments: NamedValues = (), *, increments: NamedValues = ()) -> None:
        """Apply both sets of changes atomically. Each name may occur only once."""
        changes = _values(assignments)
        for name, delta in _values(increments).items():
            if name in changes:
                raise ValueError("Duplicate state change")
            changes[name] = _number(self.get(name) + delta)
        for name, value in changes.items():
            if name not in self._state:
                raise ValueError("Unknown state dimension")
            if name in self._bounds:
                low, high = self._bounds[name]
                if not low <= value <= high:
                    raise ValueError("State value outside its bounds")
        self._state.update(changes)

    def save(self) -> bytes:
        history = self.memory_limit != 1 or (not self._events and self._position is not None)
        out = _Writer(b"AG02" if history else b"AG01")
        out.number(len(self._state))
        for name, value in self._state.items():
            out.text(name)
            out.reals(value)
            out.append(name in self._bounds)
            if name in self._bounds:
                out.reals(*self._bounds[name])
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
        out.extend(_checksum(out))
        return bytes(out)

    @classmethod
    def restore(cls, data: bytes) -> "Agent":
        if not isinstance(data, bytes):
            raise TypeError("Agent.restore expects snapshot bytes")
        history = data.startswith(b"AG02")
        reader = _Reader(data, b"AG02" if history else b"AG01")
        initial, bounds = [], {}
        for _ in reader.rows():
            name = reader.text()
            initial.append((name, reader.real()))
            if reader.flag():
                bounds[name] = reader.reals(2)
        limit = reader.number(maxsize) if history else 1
        agent = cls(initial, bounds=bounds, memory_limit=limit)
        cursor = reader.optional() if history else None
        events = reader.rows(limit) if history else range(reader.flag())
        for _ in events:
            label, position = reader.text(), reader.optional()
            if not history:
                cursor = position
                if reader.flag():
                    _check(position is not None)
                else:
                    position = None
            values = [(reader.text(), reader.real()) for _ in reader.rows()]
            agent.observe(Observation(label, values, position))
        if history and limit == 1:
            _check(not agent.latest and cursor is not None)
        if agent.position is not None:
            _check(cursor is not None and cursor >= agent.position)
        agent._position = cursor
        if reader.flag():
            agent._learner = OutcomeLearner._from_binary(data[reader.pos : reader.end])
        else:
            _check(reader.pos == reader.end)
        return agent

    def __reduce__(self):
        return type(self).restore, (self.save(),)
