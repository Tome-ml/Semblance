from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass

from .._snapshot import _MAX_COUNT, _name, _ordered


@dataclass(frozen=True)
class Preference:
    probabilities: dict[str, float]
    observations: int
    evidence: float

    def majority_lower_bound(self, choice: str) -> float:
        """Cantelli's lower bound on the probability that the choice share exceeds 0.5."""
        squared = max(0.0, self.probabilities[choice] - 0.5) ** 2
        return squared / (squared + self.uncertainty(choice) ** 2) if squared else 0.0

    def uncertainty(self, choice: str) -> float:
        """Posterior standard deviation of the choice probability."""
        p = self.probabilities[choice]
        return (p * (1 - p) / (self.evidence + (len(self.probabilities) + 1))) ** 0.5


def _choices(choices, *, legacy=False):
    _ordered(choices)
    choices = tuple(choices)
    for name in choices:
        _name(name, legacy=legacy)
    if len(choices) < 2 or len(set(choices)) != len(choices):
        raise ValueError("Provide at least two distinct choices")
    return choices


class PreferenceLearner:
    """Each agent starts with one permanent Dirichlet count per choice in each context."""

    def __init__(self, choices: Iterable[str], *, retention: float = 1.0):
        self._choices = _choices(choices)
        self.retention = retention
        self._counts: dict[tuple[str, str], tuple[int, dict[str, float]]] = {}

    choices = property(lambda self: self._choices)

    @property
    def retention(self):
        return self._retention

    @retention.setter
    def retention(self, value):
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError("Retention must be between zero and one")
        self._retention = value

    def __setstate__(self, state):
        if "choices" in state:
            state["_choices"] = state.pop("choices")
            self.retention = state.pop("retention")
        self.__dict__.update(state)

    def _key(self, agent, context):
        key = agent, context
        # Pickles can contain names that are no longer valid for new histories
        if type(agent) is not str or type(context) is not str or key not in self._counts:
            _name(agent, shared=True)
            _name(context, shared=True)
        return key

    def __copy__(self):
        return deepcopy(self)

    def forget(self, agent: str, context: str) -> bool:
        """Discard one preference table and return whether it existed."""
        return self._counts.pop(self._key(agent, context), None) is not None

    def predict(self, agent: str, context: str) -> Preference:
        n, weights = self._counts.get(self._key(agent, context), (0, None))
        return self._prediction(n, weights)

    def _prediction(self, n, weights):
        if weights is None:
            return Preference(dict.fromkeys(self.choices, 1 / len(self.choices)), 0, 0)
        evidence = sum(weights.values())
        total = evidence + len(self.choices)
        probabilities = {c: (w + 1) / total for c, w in weights.items()}
        if total >= 2**53:
            for choice, p in probabilities.items():
                if p == 1:
                    probabilities[choice] = 1 - 1 / total
        return Preference(probabilities, n, evidence)

    def observe(self, agent: str, context: str, choice: str) -> Preference:
        """Count the choice and return the prediction made before the update."""
        if type(choice) is not str or choice not in self.choices:
            raise ValueError("Unknown choice")
        key = self._key(agent, context)
        n, weights = self._counts.get(key, (0, None))
        if n >= _MAX_COUNT:
            raise ValueError("Preference count limit reached")
        prediction = self._prediction(n, weights)
        if not n:
            weights = dict.fromkeys(self.choices, 0.0)
        retention = self.retention
        if retention != 1:
            for category in weights:
                weights[category] *= retention
        weights[choice] += 1
        self._counts[key] = n + 1, weights
        return prediction

    def state(self, agent: str, context: str) -> dict:
        n, weights = self._counts.get(self._key(agent, context), (0, None))
        return {
            "observations": n,
            "weights": weights.copy() if weights else dict.fromkeys(self.choices, 0),
        }

    def restore(self, agent: str, context: str, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("Invalid preference state")
        n, weights = state.get("observations"), state.get("weights")
        if (
            type(n) is not int
            or not 0 <= n <= _MAX_COUNT
            or not isinstance(weights, dict)
            or weights.keys() != set(self.choices)
            or any(type(w) not in (int, float) or not 0 <= w <= n for w in weights.values())
            or sum(weights.values()) > n
            or (n and max(weights.values()) < 1)
        ):
            raise ValueError("Invalid preference counts")
        self._counts[self._key(agent, context)] = n, {c: weights[c] for c in self.choices}

    def replay(self, observations: Iterable[tuple[str, str, str]]) -> list[Preference]:
        _ordered(observations)
        fresh = PreferenceLearner(self.choices, retention=self.retention)
        predictions = []
        for observation in observations:
            _ordered(observation)
            predictions.append(fresh.observe(*observation))
        return predictions
