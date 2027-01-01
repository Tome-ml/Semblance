import _semblance_native as _core

from ._snapshot import _memory_limit, _name
from .agent import Agent as _Agent
from .agent import Bounds, NamedValues, Observation, _bounds, _values
from .learning._native import OutcomeLearner


class Agent(_Agent):
    __doc__ = _Agent.__doc__
    latest = property(lambda self: self._core.latest)
    memory_limit = property(lambda self: self._core.memory_limit)
    position = property(lambda self: self._core.position, doc=_Agent.position.__doc__)

    def __init__(
        self,
        initial: NamedValues = (),
        *,
        bounds: Bounds | None = None,
        learner: OutcomeLearner | None = None,
        memory_limit: int = 1,
    ):
        if learner is not None and not isinstance(learner, OutcomeLearner):
            raise TypeError("Expected an OutcomeLearner")
        self._attach(
            _core.Agent(
                list(_values(initial).items()),
                _bounds(bounds),
                learner._core if learner is not None else None,
                _memory_limit(memory_limit),
            )
        )

    def __copy__(self):
        agent = type(self).__new__(type(self))
        agent._attach(self._core.copy())
        return agent

    def _attach(self, core):
        self._core = core
        learner = core.learner
        self._learner = OutcomeLearner._from_core(learner) if learner is not None else None

    def get(self, name: str) -> float:
        _name(name)
        return self._core.get(name)

    def inspect(self) -> dict[str, float]:
        return self._core.inspect()

    def update(self, assignments: NamedValues = (), *, increments: NamedValues = ()) -> None:
        self._core.update(list(_values(assignments).items()), list(_values(increments).items()))

    def observe(self, event: Observation) -> None:
        if type(event) is not Observation:
            raise TypeError("Expected an Observation")
        self._core.observe(event.label, list(event.values.items()), event.position)

    def recall(self, label: str | None = None) -> tuple[Observation, ...]:
        if label is not None:
            _name(label)
        return self._core.recall(label)

    def forget(self, label: str) -> int:
        _name(label)
        return self._core.forget(label)

    def save(self) -> bytes:
        return self._core.save()

    @classmethod
    def restore(cls, data: bytes) -> "Agent":
        if not isinstance(data, bytes):
            raise TypeError("Agent.restore expects snapshot bytes")
        agent = cls.__new__(cls)
        agent._attach(_core.Agent.restore(data))
        return agent


for _method_name, _method in vars(Agent).items():
    if not _method_name.startswith("_") and callable(_method):
        _method.__doc__ = getattr(_Agent, _method_name).__doc__
