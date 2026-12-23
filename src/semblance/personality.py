from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Personality:
    valence_sensitivity: float = 1.0
    arousal_sensitivity: float = 1.0
    recovery_half_life_seconds: float = 60.0
    agency: float = 0.5
    affiliation: float = 0.5
    caution: float = 0.5
    social_susceptibility: float = 0.5

    def __post_init__(self):
        for value in (self.valence_sensitivity, self.arousal_sensitivity):
            if not isfinite(value) or value < 0:
                raise ValueError("Sensitivities must be finite and nonnegative")
        if not isfinite(self.recovery_half_life_seconds) or self.recovery_half_life_seconds <= 0:
            raise ValueError("Recovery half-life must be finite and positive")
        if not all(
            0 <= x <= 1
            for x in (self.agency, self.affiliation, self.caution, self.social_susceptibility)
        ):
            raise ValueError(
                "Agency, affiliation, caution and social susceptibility must be between zero and one"
            )
