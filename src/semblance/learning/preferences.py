from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass

from .._snapshot import _ordered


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


def _choices(choices):
    _ordered(choices)
    choices = tuple(choices)
    for name in choices:
        if not isinstance(name, str) or not name:
            raise ValueError("Expected nonempty choice names")
        if not name.isascii():
            name.encode("utf8")
    if len(choices) < 2 or len(set(choices)) != len(choices):
        raise ValueError("Provide at least two distinct choices")
    return choices


def _key(agent, context):
    if not isinstance(agent, str) or not isinstance(context, str):
        raise ValueError("Use string keys for the agent and context")
    return agent, context


class PreferenceLearner:
    """Each agent starts with one permanent Dirichlet count per choice in each context."""

    def __init__(self, choices: Iterable[str], *, retention: float = 1.0):
        self.choices = _choices(choices)
        if type(retention) not in (float, int) or not 0 <= retention <= 1:
            raise ValueError("Retention must be between zero and one")
        self.retention = retention
        self._counts: dict[tuple[str, str], tuple[int, dict[str, float]]] = {}

    def __copy__(self):
        return deepcopy(self)

    def predict(self, agent: str, context: str) -> Preference:
        state = self._counts.get(_key(agent, context))
        if state is None:
            return Preference(dict.fromkeys(self.choices, 1 / len(self.choices)), 0, 0)
        n, weights = state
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
        if choice not in self.choices:
            raise ValueError("Unknown choice")
        prediction = self.predict(agent, context)
        if prediction.observations >= 2**53 - 1:
            raise ValueError("Preference count limit reached")
        weights = (
            self._counts[agent, context][1]
            if prediction.observations
            else dict.fromkeys(self.choices, 0.0)
        )
        if self.retention != 1:
            for category in weights:
                weights[category] *= self.retention
        weights[choice] += 1
        self._counts[agent, context] = prediction.observations + 1, weights
        return prediction

    def state(self, agent: str, context: str) -> dict:
        n, weights = self._counts.get(_key(agent, context), (0, {}))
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
            or not 0 <= n <= 2**53 - 1
            or not isinstance(weights, dict)
            or weights.keys() != set(self.choices)
            or any(type(w) not in (int, float) or not 0 <= w <= n for w in weights.values())
            or sum(weights.values()) > n
            or (n and max(weights.values()) < 1)
        ):
            raise ValueError("Invalid preference counts")
        self._counts[_key(agent, context)] = n, {c: weights[c] for c in self.choices}

    def replay(self, observations: Iterable[tuple[str, str, str]]) -> list[Preference]:
        _ordered(observations)
        fresh = PreferenceLearner(self.choices, retention=self.retention)
        predictions = []
        for observation in observations:
            _ordered(observation)
            predictions.append(fresh.observe(*observation))
        return predictions
