from collections.abc import Iterable

import _semblance_native as _core

from .._snapshot import _MAX_COUNT, _name
from .outcomes import Forecast, _check
from .outcomes import OutcomeLearner as _Outcomes


class OutcomeLearner(_Outcomes):
    __doc__ = _Outcomes.__doc__

    def __init__(self, choices: Iterable[str], *, memory_limit: int = 32, decay: bool = False):
        self._configure(choices, memory_limit, decay)
        self._core = _core.Outcomes(self._choices, memory_limit, decay)

    def __copy__(self):
        return self._from_core(self._core.copy())

    def _context(self, context):
        # The SDK checks existing context keys against its own snapshot
        _name(context, shared=True, legacy=True)

    def predict(self, context: str = "", available=None) -> Forecast:
        return self._core.predict(context, self._available(context, available))

    def record(self, choice: str, consequence: float | None = None, context: str = "") -> int:
        self._context(context)
        _name(choice, legacy=True)
        if consequence is not None:
            _check(consequence)
        return self._core.record(choice, consequence, context)

    def resolve(self, token: int, consequence: float) -> None:
        _check(consequence)
        if type(token) is not int or not 0 < token <= _MAX_COUNT:
            raise ValueError("Invalid feedback token")
        self._core.resolve(token, consequence)

    def pending_feedback(self) -> tuple[tuple[int, str, str], ...]:
        return tuple((t, *pair) for t, pair in self._core.pending().items())

    def forget(self, context: str = "") -> bool:
        self._context(context)
        return self._core.forget(context)

    def save(self) -> str:
        version, token, contexts, pending = self._core.state()
        ordered = sorted(contexts.items(), key=lambda item: item[1]["token"])
        return self._encode(version, token, ordered, pending)

    def save_bytes(self) -> bytes:
        return self._core.save_bytes()

    @classmethod
    def restore(cls, data: str | bytes) -> "OutcomeLearner":
        if not isinstance(data, bytes) or not data.startswith(b"SO"):
            data = _Outcomes.restore(data).save_bytes()
        return cls._from_core(_core.Outcomes.restore(data))

    @classmethod
    def _from_core(cls, core):
        model = cls.__new__(cls)
        model._choices, model._limit, model._decay = core.configuration()
        model._core = core
        return model


for _method_name, _method in vars(OutcomeLearner).items():
    if not _method_name.startswith("_") and callable(_method):
        _method.__doc__ = getattr(_Outcomes, _method_name).__doc__
