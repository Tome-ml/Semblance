from collections.abc import Iterable, Mapping, Set
from typing import NamedTuple

from . import OutcomeLearner, backend
from .agent import _number

if backend == "native":
    import _semblance_native as _core


def _action_name(name):
    if type(name) is not str or not name.strip(" \t\n\r\v\f") or "\0" in name:
        raise ValueError("Expected a nonblank action name without null characters")


def _ordered(actions):
    if type(actions) not in (list, tuple) and isinstance(actions, (Set, str, bytes)):
        raise TypeError("Supply actions in tie-breaking order")


def _ranked(scores):
    return tuple(sorted(scores, key=lambda entry: entry.score, reverse=True))


class UtilityScore(NamedTuple):
    name: str
    score: float
    utility: float
    learned: float
    probability: float | None


class Ranking(NamedTuple):
    best: str | None
    scores: tuple[UtilityScore, ...]
    excluded: tuple[str, ...]

    @property
    def ranked(self) -> tuple[UtilityScore, ...]:
        """Return scores from highest to lowest, preserving input order on ties."""
        return _ranked(self.scores)


def evaluate_actions(
    utilities: Mapping[str, float | None] | Iterable[tuple[str, float | None]],
    *,
    learner: OutcomeLearner | None = None,
    context: str = "",
    influence: float = 0.0,
) -> Ranking:
    """Rank host utilities without recording a choice. None excludes an action.

    Influence adds that many utility units times the predicted choice probability.
    """
    if learner is not None and not isinstance(learner, OutcomeLearner):
        raise TypeError("Expected an OutcomeLearner")
    if not isinstance(context, str):
        raise ValueError("Expected a named context")
    influence = _number(influence)
    if influence and learner is None:
        raise ValueError("Nonzero influence requires an OutcomeLearner")
    _ordered(utilities)
    items = utilities.items() if isinstance(utilities, Mapping) else utilities
    actions = {}
    for name, utility in items:
        _action_name(name)
        if name in actions:
            raise ValueError("Duplicate action name")
        actions[name] = None if utility is None else _number(utility)
    if backend == "native":
        model = learner._core if learner is not None else None
        return _core.evaluate_actions(list(actions.items()), model, context, influence)

    available = [name for name, value in actions.items() if value is not None]
    probabilities = {}
    if learner is not None and available:
        probabilities, _ = learner._distribution(context, available)
    scores = []
    excluded = []
    for name, utility in actions.items():
        if utility is None:
            excluded.append(name)
            continue
        probability = probabilities.get(name)
        learned = influence * probability if probability is not None else 0.0
        score = _number(utility + learned)
        scores.append(UtilityScore(name, score, utility, learned, probability))
    best = max(scores, key=lambda entry: entry.score, default=None)
    return Ranking(best.name if best else None, tuple(scores), tuple(excluded))
