from dataclasses import dataclass

from ._validation import _finite, valid
from .actions import Action as Action
from .actions import ActionEvaluation as ActionEvaluation
from .actions import ActionScore as ActionScore
from .actions import Goal as Goal
from .actions import GoalContribution as GoalContribution
from .actions import SocialContribution as SocialContribution
from .appraisal import Appraisal
from .emotion import Emotion, _unit

# Pickles and annotations refer to these records through semblance.decisions
for _record in (Action, ActionEvaluation, ActionScore, Goal, GoalContribution, SocialContribution):
    _record.__module__ = __name__


@dataclass(frozen=True)
class Decision:
    """A character's response and the tendencies used to score available actions."""

    appraisal: Appraisal
    emotion: Emotion
    self_preservation: float
    cooperation: float
    hesitation: float
    avoidance: float
    withdrawal: float
    initiative: float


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
    """Estimate relative task costs without predicting success."""
    a, e = appraisal, emotion
    strain = body.strain if body else 0.0
    exertion = body.exertion if body and body.exertion is not None else 0.0
    if not all(
        valid(x, 0, 1)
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
    ) or not (valid(expectation, -1, 1) and _finite(a.remembered_adversity)):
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


_PRESERVATION_DANGER = 0.5
_PRESERVATION_FEAR = 0.3
_PRESERVATION_CAUTION = 0.2
_ANGER_PENALTY = 0.3
_AVOIDANCE_PRESERVATION = 0.6
_WITHDRAWAL_PRESERVATION = 0.4
_INITIATIVE_RISK = 0.3
_INITIATIVE_UNCERTAINTY = 0.2


def tendencies(traits, appraisal: Appraisal, e: Emotion) -> Decision:
    control, uncertainty = appraisal.control, appraisal.uncertainty
    composure = e.composure
    preserve = _unit(
        _PRESERVATION_DANGER * appraisal.danger
        + _PRESERVATION_FEAR * e.fear
        + _PRESERVATION_CAUTION * traits.caution
    )
    return Decision(
        appraisal,
        e,
        preserve,
        cooperation=_unit(
            0.55 * traits.affiliation
            + 0.3 * composure
            + 0.15 * max(e.valence, 0)
            - _ANGER_PENALTY * e.anger
        ),
        hesitation=_unit(0.4 * uncertainty + 0.3 * e.fear + 0.3 * (1 - control)),
        avoidance=_unit(_AVOIDANCE_PRESERVATION * preserve + 0.25 * e.fear + 0.15 * uncertainty),
        withdrawal=_unit(
            _WITHDRAWAL_PRESERVATION * preserve + 0.4 * e.distress + 0.2 * (1 - control)
        ),
        initiative=_unit(
            0.4 * traits.agency
            + 0.3 * control
            + 0.3 * composure
            - _INITIATIVE_RISK * preserve
            - _INITIATIVE_UNCERTAINTY * uncertainty
        ),
    )
