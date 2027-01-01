from collections.abc import Iterable

import _semblance_native as _core

from .._backend import _copy_docs
from .._validation import _MAX_COUNT, _text
from .outcomes import Forecast, _check
from .outcomes import OutcomeLearner as _Outcomes


class OutcomeLearner(_Outcomes):
    def __init__(self, choices: Iterable[str], *, memory_limit: int = 32, decay: bool = False):
        self._configure(choices, memory_limit, decay)
        self._core = _core.Outcomes(self._choices, memory_limit, decay)

    def __copy__(self):
        return self._from_core(self._core.copy())

    def _context(self, context):
        # The SDK checks existing context keys against its own snapshot
        if type(context) is not str or not _text(context):
            raise ValueError("Expected a UTF-8 context")

    def predict(self, context: str = "", available=None) -> Forecast:
        return self._core.predict(context, self._available(context, available))

    def record(self, choice: str, consequence: float | None = None, context: str = "") -> int:
        self._context(context)
        if type(choice) is not str or not _text(choice):
            raise ValueError("Expected a UTF-8 choice")
        if consequence is not None:
            _check(consequence)
        return self._core.record(choice, consequence, context)

    def resolve(self, token: int, consequence: float) -> None:
        _check(consequence)
        if type(token) is not int or not 0 < token <= _MAX_COUNT:
            raise ValueError("Invalid feedback token")
        self._core.resolve(token, consequence)

    def pending_feedback(self) -> tuple[tuple[int, str, str], ...]:
        return self._core.pending_feedback()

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


_copy_docs(OutcomeLearner, _Outcomes)
