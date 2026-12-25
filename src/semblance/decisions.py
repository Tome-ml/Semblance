from dataclasses import KW_ONLY, dataclass
from math import isfinite
from typing import NamedTuple

from .appraisal import Appraisal
from .emotion import Emotion, _unit
from .physiology import valid


@dataclass(frozen=True)
class Decision:
    appraisal: Appraisal
    emotion: Emotion
    self_preservation: float
    cooperation: float
    hesitation: float
    avoidance: float
    withdrawal: float
    initiative: float


@dataclass(frozen=True, slots=True)
class Action:
    """Game-defined weights for one candidate. Negative weights discourage it."""

    name: str
    _: KW_ONLY
    bias: float = 0.0
    self_preservation: float = 0.0
    cooperation: float = 0.0
    hesitation: float = 0.0
    avoidance: float = 0.0
    withdrawal: float = 0.0
    initiative: float = 0.0
    available: bool = True

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip(" \t\n\r\v\f") or "\0" in self.name:
            raise ValueError("Expected a nonblank action name without null characters")
        if type(self.available) is not bool:
            raise ValueError("Action availability must be a boolean")
        for weight in (
            self.bias,
            self.self_preservation,
            self.cooperation,
            self.hesitation,
            self.avoidance,
            self.withdrawal,
            self.initiative,
        ):
            if not valid(weight, -1, 1):
                raise ValueError("Action bias and weights must be in [-1, 1]")

    def _score(self, decision: Decision, probability: float | None, influence: float):
        preservation = self.self_preservation * decision.self_preservation
        cooperation = self.cooperation * decision.cooperation
        hesitation = self.hesitation * decision.hesitation
        avoidance = self.avoidance * decision.avoidance
        withdrawal = self.withdrawal * decision.withdrawal
        initiative = self.initiative * decision.initiative
        learned = influence * probability if probability is not None else 0.0
        score = (
            self.bias
            + preservation
            + cooperation
            + hesitation
            + avoidance
            + withdrawal
            + initiative
            + learned
        )
        return ActionScore(
            self.name,
            score,
            self.bias,
            preservation,
            cooperation,
            hesitation,
            avoidance,
            withdrawal,
            initiative,
            learned,
            probability,
        )


class ActionScore(NamedTuple):
    """Each tendency field holds its signed contribution to the score."""

    name: str
    score: float
    bias: float
    self_preservation: float
    cooperation: float
    hesitation: float
    avoidance: float
    withdrawal: float
    initiative: float
    learned: float
    probability: float | None


class ActionEvaluation(NamedTuple):
    best: str | None
    scores: tuple[ActionScore, ...]
    excluded: tuple[str, ...]

    @property
    def ranked(self) -> tuple[ActionScore, ...]:
        """Rank on demand, keeping input order for equal scores."""
        return tuple(sorted(self.scores, key=lambda entry: entry.score, reverse=True))


@dataclass(frozen=True)
class Performance:
    load: float
    motor_stability: float
    attention_stability: float
    latency_cost: float


def performance(
    traits,
    appraisal: Appraisal,
    emotion: Emotion,
    proficiency: float,
    resilience: float,
    pressure: float,
    expectation: float = 0.0,
    body=None,
) -> Performance:
    """Estimate relative costs for a practiced task without predicting success"""
    a, e = appraisal, emotion
    strain = body.strain if body else 0.0
    exertion = (body.exertion or 0.0) if body else 0.0
    if not all(
        0 <= x <= 1
        for x in (
            proficiency,
            resilience,
            pressure,
            strain,
            exertion,
            a.control,
            a.uncertainty,
            a.familiarity,
            a.danger,
            e.fear,
            e.distress,
            e.anger,
            e.arousal,
            traits.agency,
            traits.caution,
        )
    ) or not (-1 <= expectation <= 1 and isfinite(a.remembered_adversity)):
        raise ValueError("Invalid task performance input")
    control = 0.7 * a.control + 0.3 * traits.agency
    threat = _unit(a.danger + 0.15 * expectation)
    demand = 0.32 * pressure + 0.28 * e.distress + 0.20 * e.fear + 0.20 * threat
    load = _unit(demand * (1 + 0.25 * e.arousal * (1 - control)) + 0.18 * strain)
    cost = load * (1 - 0.35 * resilience) * (1 - 0.30 * proficiency) * (1 - 0.18 * a.familiarity)
    motor = cost * (0.55 + 0.25 * (1 - e.composure) + 0.20 * (1 - control)) + 0.2 * exertion
    attention = cost * (0.45 + 0.35 * a.uncertainty + 0.20 * (1 - control))
    latency = attention * (0.45 + 0.35 * traits.caution + 0.20 * a.uncertainty)
    return Performance(load, 1 - _unit(motor), 1 - attention, latency)


def tendencies(traits, appraisal: Appraisal, e: Emotion) -> Decision:
    control, uncertainty = appraisal.control, appraisal.uncertainty
    composure = e.composure
    preserve = _unit(0.5 * appraisal.danger + 0.3 * e.fear + 0.2 * traits.caution)
    return Decision(
        appraisal,
        e,
        preserve,
        cooperation=_unit(
            0.55 * traits.affiliation + 0.3 * composure + 0.15 * max(e.valence, 0) - 0.3 * e.anger
        ),
        hesitation=_unit(0.4 * uncertainty + 0.3 * e.fear + 0.3 * (1 - control)),
        avoidance=_unit(0.6 * preserve + 0.25 * e.fear + 0.15 * uncertainty),
        withdrawal=_unit(0.4 * preserve + 0.4 * e.distress + 0.2 * (1 - control)),
        initiative=_unit(
            0.4 * traits.agency
            + 0.3 * control
            + 0.3 * composure
            - 0.3 * preserve
            - 0.2 * uncertainty
        ),
    )
