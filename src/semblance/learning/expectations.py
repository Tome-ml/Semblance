from dataclasses import dataclass

from .._validation import _MAX_COUNT


@dataclass(frozen=True)
class Expectation:
    """Support is the retained weight of observations under a uniform beta prior."""

    adverse: float = 0
    observations: int = 0
    evidence: float | None = None

    def __post_init__(self):
        support = self.support
        if (
            type(self.observations) is not int
            or not 0 <= self.observations <= _MAX_COUNT
            or type(support) not in (float, int)
            or not 0 <= support <= self.observations
            or type(self.adverse) not in (float, int)
            or not 0 <= self.adverse <= support
        ):
            raise ValueError("Invalid binary evidence")

    @property
    def support(self) -> float:
        return self.observations if self.evidence is None else self.evidence

    @property
    def probability(self) -> float:
        total = self.support + 2
        p = (self.adverse + 1) / total
        # At the count limit the prior for the other outcome can round away
        return 1 - 1 / total if p == 1 else p

    @property
    def uncertainty(self) -> float:
        """Posterior standard deviation of the adverse outcome probability."""
        p = self.probability
        return (p * (1 - p) / (self.support + 3)) ** 0.5

    @property
    def influence(self) -> float:
        return (2 * self.probability - 1) * self.support / (self.support + 2)

    def updated(self, adverse, retention, weight):
        if (
            type(adverse) is not bool
            or type(retention) not in (float, int)
            or not 0 <= retention <= 1
            or type(weight) not in (float, int)
            or not 0 < weight <= 1
        ):
            raise ValueError("Invalid binary observation, retention or weight")
        return Expectation(
            self.adverse * retention + weight * adverse,
            self.observations + 1,
            self.support * retention + weight,
        )
