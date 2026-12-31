from collections.abc import Iterable

import _semblance_native as _core

from .._backend import _Owner
from .outcomes import Forecast, _check, _outcome_choices
from .outcomes import OutcomeLearner as _Outcomes


class OutcomeLearner(_Owner, _Outcomes):
    __doc__ = _Outcomes.__doc__
    choices = property(lambda self: self._choices)
    memory_limit = property(lambda self: self._limit)
    decay = property(lambda self: self._decay)

    def __init__(self, choices: Iterable[str], *, memory_limit: int = 32, decay: bool = False):
        self._choices = _outcome_choices(choices, memory_limit, decay)
        self._limit = memory_limit
        self._decay = decay
        self._core = _core.Outcomes(self.choices, memory_limit, decay)

    def predict(self, context: str = "", available=None) -> Forecast:
        keys = self.choices if available is None else tuple(available)
        if not isinstance(context, str) or (
            available is not None and any(not isinstance(k, str) for k in keys)
        ):
            raise ValueError("Expected named context and available choices")
        return self._core.predict(context, keys)

    def record(self, choice: str, consequence: float | None = None, context: str = "") -> int:
        if not isinstance(choice, str) or not isinstance(context, str):
            raise ValueError("Invalid choice or context")
        if consequence is not None:
            _check(consequence)
        return self._core.record(choice, consequence, context)

    def resolve(self, token: int, consequence: float) -> None:
        _check(consequence)
        if type(token) is not int or not 0 < token < 2**53:
            raise ValueError("Invalid feedback token")
        self._core.resolve(token, consequence)

    def pending_feedback(self) -> tuple[tuple[int, str, str], ...]:
        return tuple((t, *pair) for t, pair in self._core.pending().items())

    def forget(self, context: str = "") -> bool:
        if not isinstance(context, str):
            raise ValueError("Expected a named context")
        return self._core.forget(context)

    def save(self) -> str:
        version, token, contexts, pending = self._core.state()
        ordered = sorted(contexts.items(), key=lambda item: item[1]["token"])
        return self._encode(version, token, ordered, pending)

    def save_bytes(self) -> bytes:
        return self._core.save_bytes()

    @classmethod
    def restore(cls, data: str | bytes) -> "OutcomeLearner":
        return cls._from_core(_core.Outcomes.restore(_Outcomes.restore(data)))

    @classmethod
    def _from_core(cls, core):
        model = cls.__new__(cls)
        model._choices, model._limit, model._decay = core.configuration()
        model._core = core
        return model


for _name, _method in vars(OutcomeLearner).items():
    if not _name.startswith("_") and callable(_method):
        _method.__doc__ = getattr(_Outcomes, _name).__doc__
