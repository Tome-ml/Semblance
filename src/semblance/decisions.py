from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from math import isfinite
from typing import NamedTuple

from .appraisal import Appraisal
from .emotion import Emotion, _unit
from .physiology import valid
from .social import Relationship, _identifier

_GOAL_LIMIT = 64


@dataclass(frozen=True, slots=True)
class Goal:
    name: str
    priority: float = 1.0
    motivation: float = 1.0
    progress: float = 0.0
    active: bool = True

    def __post_init__(self):
        _identifier(self.name)
        if type(self.active) is not bool or not all(
            valid(x, 0, 1) for x in (self.priority, self.motivation, self.progress)
        ):
            raise ValueError("Expected goal values in [0, 1] and a boolean active flag")

    @property
    def effective_priority(self) -> float:
        return self.priority * self.motivation * (1.0 - self.progress) if self.active else 0.0


class GoalContribution(NamedTuple):
    name: str
    effective_priority: float
    alignment: float
    contribution: float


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
class SocialContribution:
    relationship: Relationship
    trust: float
    affinity: float
    familiarity: float
    threat: float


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
    goals: Mapping[str, float] | tuple[tuple[str, float], ...] = ()
    other_id: str | None = None
    trust: float = 0.0
    affinity: float = 0.0
    familiarity: float = 0.0
    threat: float = 0.0
    _social: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip(" \t\n\r\v\f") or "\0" in self.name:
            raise ValueError("Expected a nonblank action name without null characters")
        if type(self.available) is not bool:
            raise ValueError("Action availability must be a boolean")
        if self.other_id is not None:
            _identifier(self.other_id)
        social = self.trust, self.affinity, self.familiarity, self.threat
        for weight in (
            self.bias,
            self.self_preservation,
            self.cooperation,
            self.hesitation,
            self.avoidance,
            self.withdrawal,
            self.initiative,
            *social,
        ):
            if not valid(weight, -1, 1):
                raise ValueError("Action bias and weights must be in [-1, 1]")
        object.__setattr__(self, "_social", any(social))
        if type(self.goals) is tuple and not self.goals:
            return
        if not isinstance(self.goals, (Mapping, tuple)) or len(self.goals) > _GOAL_LIMIT:
            raise ValueError("Expected up to 64 goal associations")
        links = self.goals.items() if isinstance(self.goals, Mapping) else self.goals
        weights = {}
        for pair in links:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("Expected a goal name and alignment")
            name, alignment = pair
            _identifier(name)
            if name in weights or not valid(alignment, -1, 1):
                raise ValueError("Expected distinct goals with alignments in [-1, 1]")
            weights[name] = alignment
        object.__setattr__(self, "goals", tuple(sorted(weights.items())))

    def _score(self, decision, probability, influence, goals, explain, other_id, people):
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
        utility = 0.0
        details = ()
        if self.goals and goals:
            contributions = [] if explain else None
            for name, alignment in self.goals:
                goal = goals.get(name)
                if goal is None or not alignment:
                    continue
                priority = goal.effective_priority
                if priority:
                    value = priority * alignment
                    utility += value
                    if explain:
                        contributions.append(GoalContribution(name, priority, alignment, value))
            if explain:
                details = tuple(contributions)
            utility = max(-1.0, min(1.0, utility))
            score += utility
        social = None
        social_utility = 0.0
        if self._social or (explain and (self.other_id or other_id)):
            target = self.other_id or other_id
            r = people.get(target)
            if r is not None or explain:
                r = r or Relationship(target)
                trust = self.trust * r.trust
                affinity = self.affinity * r.affinity
                familiarity = self.familiarity * r.familiarity
                threat = self.threat * r.threat
                social_utility = max(-1.0, min(1.0, trust + affinity + familiarity + threat))
                score += social_utility
                if explain:
                    social = SocialContribution(r, trust, affinity, familiarity, threat)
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
            utility,
            details,
            social_utility,
            social,
        )


@dataclass(frozen=True, slots=True)
class ActionScore:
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
    goal_utility: float = 0.0
    goals: tuple[GoalContribution, ...] = ()
    social_utility: float = 0.0
    social: SocialContribution | None = None

    # Keep the slotted pickle state used by 0.6.0.
    __getstate__ = object.__getstate__
    __hash__ = None

    def __setstate__(self, state):
        self.__init__(**state[1])

    # Keep the 0.5.0 positional view fixed as named fields grow
    def __iter__(self):
        return (getattr(self, name) for name in self.__match_args__[:13])

    def __len__(self):
        return 13

    def __getitem__(self, key):
        return tuple(self)[key]

    @property
    def behavioral(self) -> float:
        return (
            self.bias
            + self.self_preservation
            + self.cooperation
            + self.hesitation
            + self.avoidance
            + self.withdrawal
            + self.initiative
        )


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
