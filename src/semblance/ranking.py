from collections.abc import Iterable, Mapping
from typing import NamedTuple

from . import OutcomeLearner, backend
from ._validation import _name, _number, _ordered

if backend == "native":
    import _semblance_native as _core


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

    Each score adds influence times the predicted choice probability to the utility.
    """
    if learner is not None and not isinstance(learner, OutcomeLearner):
        raise TypeError("Expected an OutcomeLearner")
    _name(context, shared=True)
    influence = _number(influence)
    if influence and learner is None:
        raise ValueError("Nonzero influence requires an OutcomeLearner")
    if isinstance(utilities, Mapping):
        items = utilities.items()
    else:
        _ordered(utilities)
        items = utilities
    actions = {}
    for name, utility in items:
        _name(name)
        if name in actions:
            raise ValueError("Duplicate action name")
        actions[name] = None if utility is None else _number(utility)
    if backend == "native":
        model = learner._core if learner is not None else None
        return _core.evaluate_actions(list(actions.items()), model, context, influence)

    probabilities = None
    if learner is not None:
        available = [name for name, value in actions.items() if value is not None]
        if available:
            probabilities, _ = learner._distribution(context, available)
    best = best_score = None
    scores = []
    excluded = []
    for name, utility in actions.items():
        if utility is None:
            excluded.append(name)
            continue
        probability = probabilities[name] if probabilities else None
        learned = influence * probability if probability is not None else 0.0
        score = _number(utility + learned)
        if best_score is None or score > best_score:
            best, best_score = name, score
        scores.append(UtilityScore(name, score, utility, learned, probability))
    return Ranking(best, tuple(scores), tuple(excluded))
