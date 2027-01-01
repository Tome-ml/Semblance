import json
from collections.abc import Mapping
from dataclasses import KW_ONLY, MISSING, asdict, dataclass, field
from typing import NamedTuple

from ._snapshot import _identifier, _name, _ordered
from .physiology import valid
from .ranking import _ranked
from .social import Relationship

_GOAL_LIMIT = 64
_ZERO = 0.0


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


def _restore_goals(data: str) -> dict[str, Goal]:
    snapshot = json.loads(data)
    if type(snapshot) is not list or len(snapshot) != 2:
        raise ValueError("Invalid goal snapshot")
    version, rows = snapshot
    if version != "SG01" or type(rows) is not list or len(rows) > _GOAL_LIMIT:
        raise ValueError("Invalid goal snapshot")
    restored = {}
    for row in rows:
        if type(row) is not list or len(row) != 5:
            raise ValueError("Invalid goal record")
        goal = Goal(*row)
        if goal.name in restored or goal.progress == 1:
            raise ValueError("Duplicate or completed goal")
        restored[goal.name] = goal
    return restored


class GoalContribution(NamedTuple):
    name: str
    effective_priority: float
    alignment: float
    contribution: float


@dataclass(frozen=True, slots=True)
class SocialContribution:
    relationship: Relationship
    trust: float
    affinity: float
    familiarity: float
    threat: float


@dataclass(frozen=True, slots=True)
class Action:
    """Bias and weights range from -1 to 1. Social weights require a target at evaluation."""

    name: str
    _: KW_ONLY
    bias: float = 0.0
    self_preservation: float = _ZERO
    cooperation: float = _ZERO
    hesitation: float = _ZERO
    avoidance: float = _ZERO
    withdrawal: float = _ZERO
    initiative: float = _ZERO
    available: bool = True
    goals: Mapping[str, float] | tuple[tuple[str, float], ...] = ()
    other_id: str | None = None
    trust: float = 0.0
    affinity: float = 0.0
    familiarity: float = 0.0
    threat: float = 0.0
    _social: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _name(self.name)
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


class _ScoreField:
    def __init__(self, index, default=MISSING):
        self.index = index
        self.default = default

    def __get__(self, score, owner=None):
        if score is not None:
            return score._values[self.index]
        # Raising AttributeError tells dataclasses the field has no default
        if self.default is MISSING:
            raise AttributeError
        return self.default


@dataclass(frozen=True)
class ActionScore:
    """The score combines behavior (including bias), learning and two utilities.

    The learned term is probability times influence. Goal and social contributions
    are summed separately and each total is clamped to [-1, 1].
    """

    __slots__ = ("_values",)
    __hash__ = None

    name: str = _ScoreField(0)
    score: float = _ScoreField(1)
    bias: float = _ScoreField(2)
    self_preservation: float = _ScoreField(3)
    cooperation: float = _ScoreField(4)
    hesitation: float = _ScoreField(5)
    avoidance: float = _ScoreField(6)
    withdrawal: float = _ScoreField(7)
    initiative: float = _ScoreField(8)
    learned: float = _ScoreField(9)
    probability: float | None = _ScoreField(10)
    goal_utility: float = _ScoreField(11, 0.0)
    goals: tuple[GoalContribution, ...] = _ScoreField(12, ())
    social_utility: float = _ScoreField(13, 0.0)
    social: SocialContribution | None = _ScoreField(14, None)

    def __new__(cls, *args, **kwargs):
        score = object.__new__(cls)
        # The 0.5 named tuple pickle passes all fields to __new__ and skips __init__
        if len(args) == 13 and not kwargs:
            object.__setattr__(score, "_values", args + (0.0, None))
        return score

    def __init__(
        self,
        name: str,
        score: float,
        bias: float,
        self_preservation: float,
        cooperation: float,
        hesitation: float,
        avoidance: float,
        withdrawal: float,
        initiative: float,
        learned: float,
        probability: float | None,
        goal_utility: float = 0.0,
        goals: tuple[GoalContribution, ...] = (),
        social_utility: float = 0.0,
        social: SocialContribution | None = None,
    ) -> None:
        # One tuple avoids a separate object.__setattr__ call for each field
        object.__setattr__(
            self,
            "_values",
            (
                name,
                score,
                bias,
                self_preservation,
                cooperation,
                hesitation,
                avoidance,
                withdrawal,
                initiative,
                learned,
                probability,
                goal_utility,
                goals,
                social_utility,
                social,
            ),
        )

    # Keep the public constructor signature visible to inspect.signature
    __new__.__wrapped__ = __init__

    # Preserve the slotted pickle layout from 0.6.0
    def __getstate__(self):
        return None, dict(zip(self.__match_args__, self._values, strict=True))

    def __setstate__(self, state):
        if hasattr(self, "_values"):
            raise AttributeError("Cannot replace an initialized score")
        self.__init__(**state[1])

    # Preserve 13-field unpacking and slicing from 0.5.0
    def __iter__(self):
        return iter(self._values[:13])

    def __len__(self):
        return 13

    def __getitem__(self, key):
        return self._values[:13][key]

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

    def as_dict(self) -> dict:
        """Return a JSON-ready copy with scores in input order and names in rank order."""
        rows = []
        for score in self.scores:
            row = asdict(score)
            row["behavioral"] = score.behavioral
            row["goals"] = [g._asdict() for g in score.goals]
            if score.social:
                relationship = score.social.relationship
                row["social"]["relationship"].update(
                    direct=relationship.direct._asdict(),
                    witnessed=relationship.witnessed._asdict(),
                    trust=relationship.trust,
                    affinity=relationship.affinity,
                    familiarity=relationship.familiarity,
                    threat=relationship.threat,
                )
            rows.append(row)
        return dict(
            best=self.best,
            scores=rows,
            excluded=list(self.excluded),
            ranked=[s.name for s in self.ranked],
        )

    @property
    def ranked(self) -> tuple[ActionScore, ...]:
        """Return scores from highest to lowest, preserving input order on ties."""
        return _ranked(self.scores)


def _eligible_actions(actions, owner, other_id):
    _ordered(actions)
    eligible = []
    excluded = []
    seen = set()
    for action in actions:
        if not isinstance(action, Action):
            raise TypeError("Expected an Action")
        if action.name in seen:
            raise ValueError(f"Duplicate action name: {action.name!r}")
        if (action.other_id is not None and action.other_id == owner) or (
            action._social and not (action.other_id or other_id)
        ):
            raise ValueError("Social weights require a target other than the character")
        seen.add(action.name)
        if action.available:
            eligible.append(action)
        else:
            excluded.append(action.name)
    return eligible, excluded


def _score_actions(
    decision, eligible, excluded, probabilities, influence, goals, explain, other_id, people
):
    scores = []
    best = best_score = None
    previous = relationship = None
    for action in eligible:
        # Reuse default zeros in sparse scores unless multiplication can produce -0.0
        preservation = action.self_preservation
        if preservation is not _ZERO or not decision.self_preservation:
            preservation *= decision.self_preservation
        cooperation = action.cooperation
        if cooperation is not _ZERO or not decision.cooperation:
            cooperation *= decision.cooperation
        hesitation = action.hesitation
        if hesitation is not _ZERO or not decision.hesitation:
            hesitation *= decision.hesitation
        avoidance = action.avoidance
        if avoidance is not _ZERO or not decision.avoidance:
            avoidance *= decision.avoidance
        withdrawal = action.withdrawal
        if withdrawal is not _ZERO or not decision.withdrawal:
            withdrawal *= decision.withdrawal
        initiative = action.initiative
        if initiative is not _ZERO or not decision.initiative:
            initiative *= decision.initiative
        probability = probabilities[action.name] if probabilities else None
        learned = influence * probability if probability is not None else 0.0
        score = (
            action.bias
            + preservation
            + cooperation
            + hesitation
            + avoidance
            + withdrawal
            + initiative
            + learned
        )
        goal_utility = 0.0
        details = ()
        if action.goals and goals:
            contributions = [] if explain else None
            for name, alignment in action.goals:
                goal = goals.get(name)
                if goal is None or not alignment:
                    continue
                priority = goal.effective_priority
                if not priority:
                    continue
                value = priority * alignment
                goal_utility += value
                if explain:
                    contributions.append(GoalContribution(name, priority, alignment, value))
            if explain:
                details = tuple(contributions)
            goal_utility = max(-1.0, min(1.0, goal_utility))
            score += goal_utility
        social = None
        social_utility = 0.0
        if action._social or (explain and (action.other_id or other_id)):
            target = action.other_id or other_id
            if target != previous:
                previous = target
                relationship = people.get(target)
                if relationship is None and explain:
                    relationship = Relationship(target)
                if relationship is not None:
                    trust_value, affinity_value = relationship.trust, relationship.affinity
                    familiarity_value, threat_value = relationship.familiarity, relationship.threat
            if relationship is not None:
                trust = action.trust * trust_value
                affinity = action.affinity * affinity_value
                familiarity = action.familiarity * familiarity_value
                threat = action.threat * threat_value
                social_utility = max(-1.0, min(1.0, trust + affinity + familiarity + threat))
                score += social_utility
                if explain:
                    social = SocialContribution(relationship, trust, affinity, familiarity, threat)

        if best_score is None or score > best_score:
            best, best_score = action.name, score
        # All fields are known here. Bypass the legacy pickle argument check
        row = object.__new__(ActionScore)
        row.__init__(
            action.name,
            score,
            action.bias,
            preservation,
            cooperation,
            hesitation,
            avoidance,
            withdrawal,
            initiative,
            learned,
            probability,
            goal_utility,
            details,
            social_utility,
            social,
        )
        scores.append(row)
    return ActionEvaluation(best, tuple(scores), tuple(excluded))
