import json
from collections.abc import Iterable, Set
from dataclasses import replace

from .appraisal import Appraisal, appraise
from .decisions import (
    _GOAL_LIMIT,
    Action,
    ActionEvaluation,
    Decision,
    Goal,
    tendencies,
)
from .emotion import Emotion, EmotionalState
from .learning.expectations import Expectation
from .learning.outcomes import OutcomeLearner
from .memory import Experience, Memory, SocialSignal
from .personality import Personality
from .physiology import Measurement, Physiology, Profile, valid
from .social import Interaction, Relationship, SocialMemory, _identifier

_NEUTRAL = Expectation()


class Character:
    def __init__(
        self,
        character_id: str,
        personality: Personality = Personality(),
        *,
        learning: bool = False,
        memory_limit: int | None = None,
        physiology: Profile | None = None,
        recall_outcomes: bool = True,
        relationship_limit: int = 64,
    ):
        self.physiology = Physiology(physiology) if physiology is not None else None
        self.character_id = character_id
        self.personality = personality
        self.learning = learning
        self.recall_outcomes = recall_outcomes
        self._expectations: dict[tuple[str, bool], Expectation] = {}
        self._history = Memory(memory_limit)
        self._social = SocialMemory(memory_limit, relationship_limit)
        self._state = EmotionalState(personality)
        self._goals: dict[str, Goal] = {}

    def interact(self, event: Interaction) -> bool:
        """Record confirmed evidence once. Return False for a retained event ID."""
        return self._social.interact(event, self.character_id)

    def relationship(self, other_id: str) -> Relationship:
        _identifier(other_id, self.character_id)
        return self._social.people.get(other_id) or Relationship(other_id)

    def forget_relationship(self, other_id: str) -> None:
        _identifier(other_id, self.character_id)
        if self._social.people.pop(other_id, None) is None:
            raise ValueError("Unknown relationship")

    def save_relationships(self) -> str:
        return self._social.save(self.character_id)

    def restore_relationships(self, data: str) -> None:
        self._social.restore(data, self.character_id)

    @property
    def goals(self) -> tuple[Goal, ...]:
        return tuple(self._goals[name] for name in sorted(self._goals))

    def set_goal(self, goal: Goal) -> None:
        """Add an unfinished objective. Use update_goal to change an existing one."""
        if type(goal) is not Goal:
            raise TypeError("Expected a Goal")
        if goal.name in self._goals or goal.progress == 1 or len(self._goals) >= _GOAL_LIMIT:
            raise ValueError("Expected up to 64 distinct unfinished goals")
        self._goals[goal.name] = goal

    def update_goal(self, name: str, **changes) -> None:
        """Set absolute values. Progress of 1 completes and removes the goal."""
        _identifier(name)
        if name not in self._goals or not changes:
            raise ValueError("Expected changes to an existing goal")
        goal = replace(self._goals[name], **changes)
        if goal.progress == 1:
            del self._goals[name]
        else:
            self._goals[name] = goal

    def remove_goal(self, name: str) -> None:
        _identifier(name)
        if name not in self._goals:
            raise ValueError("Unknown goal")
        del self._goals[name]

    def save_goals(self) -> str:
        rows = [[g.name, g.priority, g.motivation, g.progress, g.active] for g in self.goals]
        return json.dumps(["SG01", rows], separators=(",", ":"))

    def restore_goals(self, data: str) -> None:
        """Replace only objectives, leaving the character's replay and clocks intact."""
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
        self._goals = restored

    @property
    def experience_count(self):
        return self._history.experience_count

    @property
    def memory(self) -> tuple[Experience, ...]:
        return tuple(self._history.events)

    @property
    def latest(self) -> Experience | None:
        return self._history.events[-1] if self._history.events else None

    def expectation(self, label: str, *, witnessed: bool = False) -> Expectation:
        return self._expectations.get((label, witnessed), _NEUTRAL)

    def learn(
        self,
        label: str,
        adverse: bool,
        *,
        witnessed: bool = False,
        retention: float = 1.0,
        weight: float = 1.0,
    ) -> Expectation:
        """Update expectations without repeating the emotional response"""
        if not isinstance(label, str) or not label or type(witnessed) is not bool:
            raise ValueError("Expected a named binary outcome with an explicit evidence channel")
        prior = self.expectation(label, witnessed=witnessed)
        posterior = prior.updated(adverse, retention, weight)
        if not self.learning:
            return prior
        self._expectations[label, witnessed] = posterior
        return posterior

    def emotion_at(self, time_seconds: float, *, recovery_rate: float = 1.0) -> Emotion:
        return self._state.emotion_at(time_seconds, recovery_rate=recovery_rate)

    def measure(self, sample: Measurement):
        if self.physiology is not None:
            return self.physiology.measure(sample, self)

    def advance_physiology(self, now, demand=0.0, exertion=None):
        body = self.physiology
        if body is not None:
            adjustment = (
                self.expectation("physiology/recovery/" + body.context).influence
                if body.context
                else 0.0
            )
            body.advance(now, demand, exertion, adjustment=adjustment)

    def advance(
        self,
        time_seconds: float,
        recovery_rate: float = 1.0,
        *,
        demand: float = 0.0,
        physiological_demand: float | None = None,
        exertion: float | None = None,
    ) -> None:
        """Apply sustained demand without recording another event or outcome"""
        if not 0 <= demand <= 1:
            raise ValueError("Demand must be between zero and one")
        state = self.emotion_at(time_seconds, recovery_rate=recovery_rate)
        self.advance_physiology(
            time_seconds, demand if physiological_demand is None else physiological_demand, exertion
        )
        self._state.advance(time_seconds, recovery_rate, demand, state)

    def context(self, key: str, now: float, demand: float) -> tuple[float, float]:
        return self._history.context(key, now, demand)

    def receive(
        self, signal: SocialSignal, *, recall: bool = True, expectation: Expectation | None = None
    ) -> Decision | None:
        if not isinstance(signal, SocialSignal):
            raise TypeError("Expected a SocialSignal")
        if (
            signal.recipient != self.character_id
            or signal.source == self.character_id
            or self._social.seen(signal.event_id)
        ):
            return None
        if expectation is not None and not isinstance(expectation, Expectation):
            raise TypeError("Expected an Expectation")
        before = self.emotion_at(signal.time_seconds)
        event, trace, load = self._social.interpret(
            signal, self.personality, before, recall, expectation if self.learning else None
        )
        decision = None
        if event:
            # The social prior already shaped susceptibility
            decision = self._apply(event, before, None, decide=True, recall=recall)
        self._social.record(signal, trace, load)
        return decision

    def respond(
        self, event: Experience, *, recall: bool = True, expectation: Expectation | None = None
    ) -> Decision:
        """Use expectations from before the outcome to score tendencies independently"""
        before = self.emotion_at(event.time_seconds)
        if self.learning and expectation is not None:
            event = replace(event, external_prior=expectation)
        return self._apply(event, before, event.external_prior, decide=True, recall=recall)

    def tendencies(self, appraisal: Appraisal, e: Emotion) -> Decision:
        return tendencies(self.personality, appraisal, e)

    def evaluate_actions(
        self,
        decision: Decision,
        actions: Iterable[Action],
        *,
        learner: OutcomeLearner | None = None,
        context: str = "",
        influence: float = 0.0,
        explain: bool = False,
        other_id: str | None = None,
    ) -> ActionEvaluation:
        """Score an ordered set of alternatives without observing or committing a choice."""
        if not isinstance(decision, Decision):
            raise ValueError("Expected a decision")
        if type(explain) is not bool:
            raise ValueError("Expected a boolean explanation flag")
        if other_id is not None:
            _identifier(other_id, self.character_id)
        for value in (
            decision.self_preservation,
            decision.cooperation,
            decision.hesitation,
            decision.avoidance,
            decision.withdrawal,
            decision.initiative,
        ):
            if not valid(value, 0, 1):
                raise ValueError("Expected decision tendencies in [0, 1]")
        if not isinstance(context, str) or not valid(influence, 0, 1):
            raise ValueError("Expected a named context and influence in [0, 1]")
        if learner is not None and not isinstance(learner, OutcomeLearner):
            raise TypeError("Expected an OutcomeLearner")
        if influence and (not self.learning or learner is None):
            raise ValueError("Positive influence requires learning and an OutcomeLearner")
        if isinstance(actions, (Set, str, bytes)):
            raise TypeError("Supply actions in tie-breaking order")
        eligible = []
        excluded = []
        seen = set()
        for action in actions:
            if not isinstance(action, Action):
                raise TypeError("Expected an Action")
            if action.name in seen:
                raise ValueError("Duplicate action name")
            if (action.other_id is not None and action.other_id == self.character_id) or (
                action._social and not (action.other_id or other_id)
            ):
                raise ValueError("Social weights require a target other than the character")
            seen.add(action.name)
            if action.available:
                eligible.append(action)
            else:
                excluded.append(action.name)
        probabilities = None
        if learner is not None and eligible:
            probabilities, _ = learner._distribution(context, [a.name for a in eligible])
        scores = []
        best = None
        goals = self._goals
        people = self._social.people
        for action in eligible:
            probability = probabilities[action.name] if probabilities else None
            entry = action._score(
                decision, probability, influence, goals, explain, other_id, people
            )
            scores.append(entry)
            if best is None or entry.score > best.score:
                best = entry
        return ActionEvaluation(best.name if best else None, tuple(scores), tuple(excluded))

    def respond_choice(
        self, event: Experience, learner: OutcomeLearner, *, influence: float
    ) -> Decision:
        """Use the full choice set. For delayed feedback, use respond and record separately."""
        if not valid(influence, 0, 1):
            raise ValueError("Influence must be an int or float between zero and one")
        if not self.learning:
            if event.label not in learner.choices:
                raise ValueError("Invalid choice")
            return self.respond(event)
        learner._validate_record(event.label, event.consequence, event.location)
        prior = learner.predict(event.location).probabilities[event.label]
        decision = self.respond(event)
        learner._commit(event.label, event.consequence, event.location)
        return replace(
            decision, initiative=(1 - influence) * decision.initiative + influence * prior
        )

    def observe(self, experience: Experience) -> Emotion:
        """Update emotion without appraisal or a decision"""
        before = self.emotion_at(experience.time_seconds)
        return self._apply(experience, before, experience.external_prior)

    def _apply(self, event, before, prior, *, decide=False, recall=True):
        learned = self.expectation(event.label)
        prior = prior if self.learning and prior is not None else learned
        if (
            self.learning
            and event.adverse_outcome is not None
            and learned.observations >= 2**53 - 1
        ):
            raise ValueError("Observation count limit reached")
        trace = self._history.recall(event)
        self.advance_physiology(event.time_seconds)
        appraisal = None
        if decide:
            history = trace if self.recall_outcomes else (trace[0], 0.0, 0.0, 0.0)
            appraisal = appraise(
                event,
                self.personality,
                prior,
                history if recall else (0.0, 0.0, 0.0, 0.0),
                self.physiology,
                self.expectation,
            )
        elif self.physiology is not None:
            cue = event.danger if event.stimulus is None else event.stimulus
            self.physiology.cue(event.time_seconds, cue)
        if self.learning and event.adverse_outcome is not None:
            self.learn(event.label, event.adverse_outcome)
        emotion = self._state.respond(event, before, appraisal, prior if self.learning else None)
        self._history.record(event, trace, learning=self.learning)
        return self.tendencies(appraisal, emotion) if decide else emotion

    def replay(
        self,
        observations: Iterable[Experience | SocialSignal | Measurement | Interaction],
        *,
        learning: bool | None = None,
        decisions: bool = False,
        recall: bool = True,
    ) -> list[Emotion] | list[Decision]:
        fresh = Character(
            self.character_id,
            self.personality,
            memory_limit=self._history.events.maxlen,
            physiology=self.physiology.profile if self.physiology else None,
            learning=self.learning if learning is None else learning,
            recall_outcomes=self.recall_outcomes,
            relationship_limit=self._social.capacity,
        )
        results = []
        for event in observations:
            if isinstance(event, Interaction):
                fresh.interact(event)
            elif isinstance(event, Measurement):
                fresh.measure(event)
            elif isinstance(event, Experience) and event.signal is None:
                results.append(
                    fresh.respond(event, recall=recall) if decisions else fresh.observe(event)
                )
            else:
                prior = None
                if isinstance(event, Experience):
                    event, prior = event.signal, event.external_prior
                response = fresh.receive(event, recall=recall, expectation=prior)
                if response:
                    results.append(response if decisions else response.emotion)
        return results
