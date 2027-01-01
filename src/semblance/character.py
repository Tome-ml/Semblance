import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from sys import float_info

from ._snapshot import _identifier, _name, _ordered, _text
from .actions import (
    _GOAL_LIMIT,
    Action,
    ActionEvaluation,
    Goal,
    _eligible_actions,
    _restore_goals,
    _score_actions,
)
from .adaptation import Adaptation, _Adaptation
from .appraisal import Appraisal, appraise
from .decisions import Decision, tendencies
from .emotion import Emotion, EmotionalState
from .learning.expectations import Expectation
from .learning.outcomes import OutcomeLearner
from .memory import Experience, Memory, SocialSignal
from .personality import Personality
from .physiology import (
    _MEASUREMENT_PREFIXES,
    _RECOVERY,
    Measurement,
    Physiology,
    Profile,
    _validate_body,
    valid,
)
from .social import _RELATIONSHIP_LIMIT, Interaction, Relationship, SocialMemory

_NEUTRAL = Expectation()


@dataclass(frozen=True, slots=True)
class BodyState:
    """Physiological state with time in seconds. Unobserved exertion is None."""

    profile: Profile
    time: float | None
    activation: float
    acute: float
    strain: float
    demand: float
    exertion: float | None
    recovered: float
    context: str | None
    last_sample: float | None
    pending: Measurement | None


@dataclass(frozen=True, slots=True)
class CharacterState:
    """A read-only snapshot with times in simulation seconds."""

    character_id: str
    personality: Personality
    time: float | None
    emotion: Emotion
    physiology: BodyState | None
    learning: bool
    recall_outcomes: bool
    experience_count: int
    retained: int
    memory_limit: int | None
    latest: Experience | None
    contexts: tuple[str, ...]
    goals: tuple[Goal, ...]
    relationships: tuple[Relationship, ...]
    relationship_limit: int
    last_interaction: float | None
    last_signal: float | None
    expectations: tuple[tuple[str, bool, Expectation], ...]
    adaptation_enabled: bool
    adaptation_time: float
    last_adaptation_id: int
    adaptations: tuple[Adaptation, ...]


def _validate_channel(label, witnessed):
    if not _text(label) or not label or type(witnessed) is not bool:
        raise ValueError("Expected a named binary outcome with an explicit evidence channel")


class Character:
    """Process experiences in chronological order using simulation time in seconds.

    Set memory_limit to bound retained experiences. Learning and experimental
    adaptation are independent and both default to off.
    """

    def __init__(
        self,
        character_id: str,
        personality: Personality = Personality(),
        *,
        learning: bool = False,
        memory_limit: int | None = None,
        physiology: Profile | None = None,
        recall_outcomes: bool = True,
        relationship_limit: int = _RELATIONSHIP_LIMIT,
        adaptation: bool = False,
    ):
        self.physiology = Physiology(physiology) if physiology is not None else None
        self.character_id = character_id
        self.personality = personality
        self.learning = learning
        self.recall_outcomes = recall_outcomes
        self._expectations: dict[tuple[str, bool], Expectation] = {}
        self._measurements: dict[str, Expectation] = {}
        self._history = Memory(memory_limit)
        self._social = SocialMemory(memory_limit, relationship_limit)
        self._state = EmotionalState(personality)
        self._goals: dict[str, Goal] = {}

        self._adaptation = None
        self.set_adaptation(adaptation)

    @property
    def experience_count(self) -> int:
        return self._history.experience_count

    @property
    def memory(self) -> tuple[Experience, ...]:
        return tuple(self._history.events)

    @property
    def latest(self) -> Experience | None:
        return self._history.events[-1] if self._history.events else None

    def inspect(self) -> CharacterState:
        """Read committed state without advancing time.

        Use the Decision from respond for tendencies. Expectations are triples of
        (label, witnessed, estimate). Adaptations use danger 0.5 at the later of the
        emotion and adaptation clocks. For a specific cue, call adaptation_at before respond.
        """
        physiology = self.physiology
        adaptation = self._adaptation
        social = self._social
        when = self._state._emotion_time
        clock = adaptation.time if adaptation else 0.0
        now = max(clock, when or 0.0)
        body = None
        if physiology is not None:
            body = BodyState(
                physiology.profile,
                physiology.time,
                physiology.activation,
                physiology.acute,
                physiology.strain,
                physiology.demand,
                physiology.exertion,
                physiology.recovered,
                physiology.context,
                physiology.last_sample,
                physiology.pending,
            )
        return CharacterState(
            self.character_id,
            self.personality,
            when,
            self._state._emotion,
            body,
            self.learning,
            self.recall_outcomes,
            self.experience_count,
            len(self._history.events),
            self._history.events.maxlen,
            self.latest,
            tuple(self._history._contexts),
            self.goals,
            tuple(social.people.values()),
            social.capacity,
            social._last,
            social._social_time,
            tuple(
                (label, witnessed, value)
                for (label, witnessed), value in sorted(self._expectations.items())
            ),
            bool(adaptation and adaptation.enabled),
            clock,
            adaptation.last_id if adaptation else 0,
            tuple(self.adaptation_at(label, now) for label in adaptation.traces)
            if adaptation
            else (),
        )

    def save(self) -> bytes:
        """Serialize the character for Python or C++. Save external learners separately."""
        from ._snapshot import save

        return save(self)

    @classmethod
    def restore(cls, data: bytes) -> "Character":
        """Restore a Python or C++ snapshot. Invalid snapshot bytes raise ValueError."""
        from ._restore import restore

        return restore(cls, data)

    @property
    def goals(self) -> tuple[Goal, ...]:
        return tuple(self._goals[name] for name in sorted(self._goals))

    def set_goal(self, goal: Goal) -> None:
        """Add a distinct unfinished goal. A character can have up to 64."""
        if type(goal) is not Goal:
            raise TypeError("Expected a Goal")
        if goal.name in self._goals or goal.progress == 1 or len(self._goals) >= _GOAL_LIMIT:
            raise ValueError("Expected up to 64 distinct unfinished goals")
        self._goals[goal.name] = goal

    def update_goal(self, name: str, **changes) -> None:
        """Set absolute goal values. Progress of 1 completes and removes the goal."""
        _identifier(name)
        current = self._goals.get(name)
        if current is None or not changes:
            raise ValueError("Expected changes to an existing goal")
        goal = replace(current, **changes)
        if goal.progress == 1:
            del self._goals[name]
        else:
            self._goals[name] = goal

    def remove_goal(self, name: str) -> None:
        _identifier(name)
        if self._goals.pop(name, None) is None:
            raise ValueError("Unknown goal")

    def save_goals(self) -> str:
        rows = [[g.name, g.priority, g.motivation, g.progress, g.active] for g in self.goals]
        return json.dumps(["SG01", rows], separators=(",", ":"))

    def restore_goals(self, data: str) -> None:
        """Replace goals without changing history or simulation time."""
        self._goals = _restore_goals(data)

    def interact(self, event: Interaction) -> bool:
        """Record interactions in time order. Return False for a duplicate ID still in memory."""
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

    def set_adaptation(self, enabled: bool) -> None:
        """Pause or resume experimental adaptation without clearing the evidence."""
        if type(enabled) is not bool:
            raise ValueError("Expected a boolean adaptation flag")
        if self._adaptation is not None:
            self._adaptation.enabled = enabled
        elif enabled:
            self._adaptation = _Adaptation()

    def adaptation_at(self, label: str, time_seconds: float, danger: float = 0.5) -> Adaptation:
        """Preview the effect of adaptation on danger in [0, 1] without advancing time."""
        self._check_adaptation_time(time_seconds)
        return (self._adaptation or _Adaptation(False)).inspect(label, time_seconds, danger)

    def _check_adaptation_time(self, now):
        last = self._state._emotion_time
        if not valid(now, 0 if last is None else max(0, last), float_info.max):
            raise ValueError("Invalid or out-of-order adaptation time")

    def resolve_adaptation(self, event_id: int, time_seconds: float, adverse: bool) -> None:
        """Resolve a pending cue once. Use False only for confirmed safety."""
        self._check_adaptation_time(time_seconds)
        if self._adaptation is None:
            raise ValueError("Enable adaptation before submitting tagged events or feedback")
        self._adaptation.resolve(event_id, time_seconds, adverse)

    def reset_adaptation(self, label: str | None = None) -> None:
        if label is not None:
            _identifier(label)
        if self._adaptation is not None:
            if label is None:
                self._adaptation.traces.clear()
            else:
                self._adaptation.traces.pop(label, None)

    def save_adaptation(self) -> str:
        return (self._adaptation or _Adaptation(False)).save()

    def restore_adaptation(self, data: str) -> None:
        state = _Adaptation.restore(data)
        old = self._adaptation
        if old is None and not state.enabled and not state.last_id:
            return
        if old and old.snapshot() == state.snapshot():
            return
        if self.experience_count or state.last_id:
            state.origin = self.experience_count, state.last_id
        self._adaptation = state

    def expectation(self, label: str, *, witnessed: bool = False) -> Expectation:
        _validate_channel(label, witnessed)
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
        """With learning enabled, update the expectation without replaying the event."""
        prior = self.expectation(label, witnessed=witnessed)
        posterior = prior.updated(adverse, retention, weight)
        if not self.learning:
            return prior
        self._expectations[label, witnessed] = posterior
        return posterior

    def _measurement_prior(self, label):
        return self._measurements.get(label, _NEUTRAL)

    def _separate_measurements(self):
        return bool(self._measurements) or any(
            not witnessed and key.startswith(_MEASUREMENT_PREFIXES)
            for key, witnessed in self._expectations
        )

    def _restore_shared_measurements(self):
        # Older saves used direct outcomes as the starting prior for both channels
        self._measurements = {
            key: value
            for (key, witnessed), value in self._expectations.items()
            if not witnessed and key.startswith(_MEASUREMENT_PREFIXES)
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_measurements" not in state:
            self._restore_shared_measurements()

    def measure(self, sample: Measurement) -> tuple[Expectation, bool, Expectation] | None:
        if self.physiology is not None:
            return self.physiology.measure(sample, self)

    def advance_physiology(
        self, now: float, demand: float = 0.0, exertion: float | None = None
    ) -> None:
        body = self.physiology
        if body is None:
            _validate_body(now, demand, exertion)
        else:
            adjustment = (
                self._measurement_prior(_RECOVERY + body.context).influence if body.context else 0.0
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
        """Apply demand in [0, 1] up to the given time without recording an experience."""
        if not valid(demand, 0, 1):
            raise ValueError("Demand must be between zero and one")
        state = self.emotion_at(time_seconds, recovery_rate=recovery_rate)
        self.advance_physiology(
            time_seconds, demand if physiological_demand is None else physiological_demand, exertion
        )
        self._state.advance(time_seconds, recovery_rate, demand, state)

    def context(self, key: str, now: float, demand: float) -> tuple[float, float]:
        return self._history.context(key, now, demand)

    def emotion_at(self, time_seconds: float, *, recovery_rate: float = 1.0) -> Emotion:
        if self._adaptation is not None and (self._adaptation.enabled or self._adaptation.last_id):
            self._adaptation.check_time(time_seconds)
        return self._state.emotion_at(time_seconds, recovery_rate=recovery_rate)

    def receive(
        self, signal: SocialSignal, *, recall: bool = True, expectation: Expectation | None = None
    ) -> Decision | None:
        if type(recall) is not bool:
            raise ValueError("Expected a boolean recall flag")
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
        """Commit the experience and base the decision on the prior expectation.

        An untagged binary outcome updates Bayesian expectations when learning is enabled.
        """
        if type(recall) is not bool:
            raise ValueError("Expected a boolean recall flag")
        if not isinstance(event, Experience):
            raise TypeError("respond expects an Experience")
        before = self.emotion_at(event.time_seconds)
        if self.learning and expectation is not None:
            event = replace(event, external_prior=expectation)
        return self._apply(event, before, event.external_prior, decide=True, recall=recall)

    def respond_choice(
        self, event: Experience, learner: OutcomeLearner, *, influence: float
    ) -> Decision:
        """With learning enabled, adjust initiative using the full choice set and record the choice.

        For delayed feedback, call respond and record separately to keep the feedback token.
        """
        if not valid(influence, 0, 1):
            raise ValueError("Influence must be an int or float between zero and one")
        if not isinstance(event, Experience) or not isinstance(learner, OutcomeLearner):
            raise TypeError("Expected an Experience and OutcomeLearner")
        if not self.learning:
            if event.label not in learner.choices:
                raise ValueError("Invalid choice")
            return self.respond(event)
        learner._validate_record(event.label, event.consequence, event.location)
        probabilities, _ = learner._distribution(event.location, learner.choices)
        prior = probabilities[event.label]
        decision = self.respond(event)
        learner._commit(event.label, event.consequence, event.location)
        return replace(
            decision, initiative=(1 - influence) * decision.initiative + influence * prior
        )

    def observe(self, experience: Experience) -> Emotion:
        """Record the experience and update emotion without appraisal or a decision."""
        if not isinstance(experience, Experience):
            raise TypeError("observe expects an Experience")
        before = self.emotion_at(experience.time_seconds)
        return self._apply(experience, before, experience.external_prior)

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
        """Score available actions without executing a choice or updating the learner.

        Scores follow input order. The first tied action wins. Set explain=True for
        per-goal and relationship contributions. Record the executed choice separately.
        """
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
            if (type(value) is not float and type(value) is not int) or not 0 <= value <= 1:
                raise ValueError("Expected decision tendencies in [0, 1]")
        _name(context, shared=True)
        if not valid(influence, 0, 1):
            raise ValueError("Expected influence in [0, 1]")
        if learner is not None and not isinstance(learner, OutcomeLearner):
            raise TypeError("Expected an OutcomeLearner")
        if influence and (not self.learning or learner is None):
            raise ValueError("Positive influence requires learning and an OutcomeLearner")
        eligible, excluded = _eligible_actions(actions, self.character_id, other_id)
        probabilities = None
        if learner is not None and eligible:
            probabilities, _ = learner._distribution(context, [a.name for a in eligible])
        return _score_actions(
            decision,
            eligible,
            excluded,
            probabilities,
            influence,
            self._goals,
            explain,
            other_id,
            self._social.people,
        )

    def _replay_options(self):
        return (
            self._history.events.maxlen,
            self._social.capacity,
            bool(self._adaptation and self._adaptation.enabled),
        )

    def replay(
        self,
        observations: Iterable[Experience | SocialSignal | Measurement | Interaction],
        *,
        learning: bool | None = None,
        decisions: bool = False,
        recall: bool = True,
    ) -> list[Emotion] | list[Decision]:
        _ordered(observations)
        if (
            type(recall) is not bool
            or type(decisions) is not bool
            or (learning is not None and type(learning) is not bool)
        ):
            raise ValueError("Expected boolean replay flags")
        limit, capacity, enabled = self._replay_options()
        body = self.physiology
        fresh = type(self)(
            self.character_id,
            self.personality,
            memory_limit=limit,
            physiology=body.profile if body else None,
            learning=self.learning if learning is None else learning,
            recall_outcomes=self.recall_outcomes,
            relationship_limit=capacity,
            adaptation=enabled,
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

    def _apply(self, event, before, prior, *, decide=False, recall=True):
        if self._history.experience_count == 2**64 - 1:
            raise ValueError("Experience count limit reached")
        adaptation = self._adaptation
        tag = event.adaptation_id
        if tag:
            if adaptation is None:
                raise ValueError("Enable adaptation before submitting tagged events or feedback")
            adaptation.validate(event)
        # An external prior affects the response but never replaces local evidence
        key = event.label, False
        learned = self._expectations.get(key, _NEUTRAL)
        if not self.learning or prior is None:
            prior = learned
        posterior = None
        if self.learning and not tag and event.adverse_outcome is not None:
            posterior = learned.updated(event.adverse_outcome, 1.0, 1.0)
        trace = self._history.recall(event)
        if self.physiology is not None:
            self.advance_physiology(event.time_seconds)
        appraisal = None
        if decide:
            history = trace
            if not recall:
                history = (0.0, 0.0, 0.0, 0.0)
            elif not self.recall_outcomes:
                history = (trace[0], 0.0, 0.0, 0.0)
            appraisal = appraise(
                event,
                self.personality,
                prior,
                history,
                self.physiology,
                self._measurement_prior,
                adaptation if adaptation and adaptation.enabled else None,
            )
        elif self.physiology is not None:
            self.physiology.cue(event.time_seconds, event._cue())
        if posterior is not None:
            self._expectations[key] = posterior
        emotion = self._state.respond(event, before, appraisal, prior if self.learning else None)
        self._history.record(event, trace, learning=self.learning)
        if tag:
            adaptation.record(
                event.label,
                tag,
                event.time_seconds,
                event.weight,
                event.adverse_outcome,
            )
        return self.tendencies(appraisal, emotion) if decide else emotion
