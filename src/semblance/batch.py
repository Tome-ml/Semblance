from collections.abc import Iterable, Set
from typing import NamedTuple

from . import Action, ActionEvaluation, Character, Decision, OutcomeLearner, backend

if backend == "native":
    from ._native import _core


class ActionRequest(NamedTuple):
    """Requests can share an immutable action tuple in tie-breaking order."""

    character: Character
    decision: Decision
    actions: tuple[Action, ...]
    learner: OutcomeLearner | None = None
    context: str = ""
    influence: float = 0.0
    explain: bool = False
    other_id: str | None = None

    def _validate(self):
        if not isinstance(self.character, Character) or not isinstance(self.decision, Decision):
            raise TypeError("Expected a Character and Decision")
        if type(self.actions) is not tuple:
            raise TypeError("Supply a tuple of actions in tie-breaking order")
        if self.learner is not None and not isinstance(self.learner, OutcomeLearner):
            raise TypeError("Expected an OutcomeLearner")
        if (
            type(self.explain) is not bool
            or not isinstance(self.context, str)
            or type(self.influence) not in (float, int)
            or not 0 <= self.influence <= 1
            or (self.other_id is not None and type(self.other_id) is not str)
        ):
            raise ValueError("Invalid action request settings")


def evaluate_batch(
    requests: Iterable[ActionRequest], *, best_only: bool = False
) -> tuple[ActionEvaluation, ...] | tuple[str | None, ...]:
    """Evaluate requests in order without changing characters or learners.

    With best_only, each result is an action name or None if no action is available.
    """
    if type(best_only) is not bool:
        raise ValueError("Expected boolean best_only")
    if isinstance(requests, (Set, str, bytes)):
        raise TypeError("Supply ordered action requests")
    items = tuple(requests)
    for row in items:
        if type(row) is not ActionRequest:
            raise TypeError("Expected ActionRequest entries")
        row._validate()
    if backend == "native":
        return _core.batch(items, best_only)
    results = []
    for job in items:
        result = job.character.evaluate_actions(
            job.decision,
            job.actions,
            learner=job.learner,
            context=job.context,
            influence=job.influence,
            explain=job.explain and not best_only,
            other_id=job.other_id,
        )
        results.append(result.best if best_only else result)
    return tuple(results)


# Keep pickle paths readable by older installations
ActionRequest.__module__ = evaluate_batch.__module__ = __package__
