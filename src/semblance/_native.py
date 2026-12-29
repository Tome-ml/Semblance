"""Python adapters for native owners. Public records stay in Python."""

import json
from collections.abc import Iterable, Set
from dataclasses import replace
from sys import maxsize

import _semblance_native as _core

from ._snapshot import _check_revision
from .actions import Action as _Action
from .actions import ActionEvaluation, Goal
from .adaptation import Adaptation, _Adaptation
from .character import Character as _Character
from .character import CharacterState
from .decisions import Decision
from .emotion import Emotion
from .learning.expectations import Expectation
from .learning.outcomes import Forecast, _check
from .learning.outcomes import OutcomeLearner as _Outcomes
from .learning.preferences import _choices
from .memory import Experience, SocialSignal
from .personality import Personality
from .physiology import Measurement, Physiology, Profile, valid
from .social import Interaction, Relationship, SocialMemory, _capacity, _identifier


class Action(_Action):
    __doc__ = _Action.__doc__
    __slots__ = ("_compiled",)

    def __reduce__(self):
        from . import _restore_action

        return _restore_action, (self.__getstate__(),)

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "_compiled", _core.Option(self))


class _Owner:
    def __reduce__(self):
        from . import _restore_owner

        return _restore_owner, (self.save(),)

    def __copy__(self):
        return type(self).restore(self.save())

    def __deepcopy__(self, memo):
        return self.__copy__()


class OutcomeLearner(_Owner, _Outcomes):
    __doc__ = _Outcomes.__doc__
    choices = property(lambda self: self._choices)
    memory_limit = property(lambda self: self._limit)
    decay = property(lambda self: self._decay)

    def __init__(self, choices: Iterable[str], *, memory_limit: int = 32, decay: bool = False):
        if (
            type(memory_limit) is not int
            or not 1 <= memory_limit <= maxsize
            or type(decay) is not bool
        ):
            raise ValueError("Invalid memory limit or decay flag")
        self._choices = _choices(choices)
        self._limit = memory_limit
        self._decay = decay
        self._core = _core.Outcomes(self.choices, memory_limit, decay)

    def predict(self, context: str = "", available=None) -> Forecast:
        keys = self.choices if available is None else tuple(available)
        if not isinstance(context, str) or (
            available is not None and any(not isinstance(k, str) for k in keys)
        ):
            raise ValueError("Expected named context and available choices")
        return self._core.predict(context, keys)

    def record(self, choice: str, consequence: float | None = None, context: str = "") -> int:
        if not isinstance(choice, str) or not isinstance(context, str):
            raise ValueError("Invalid choice or context")
        if consequence is not None:
            _check(consequence)
        return self._core.record(choice, consequence, context)

    def resolve(self, token: int, consequence: float) -> None:
        _check(consequence)
        if type(token) is not int or not 0 < token < 2**53:
            raise ValueError("Invalid feedback token")
        self._core.resolve(token, consequence)

    def pending_feedback(self) -> tuple[tuple[int, str, str], ...]:
        return tuple((t, *pair) for t, pair in self._core.pending().items())

    def save(self) -> str:
        token, contexts, pending = self._core.state()
        ordered = sorted(contexts.items(), key=lambda item: item[1]["token"])
        return json.dumps(
            [
                "SO01",
                self.choices,
                self.memory_limit,
                self.decay,
                token,
                ordered,
                list(pending.items()),
            ],
            allow_nan=False,
            separators=(",", ":"),
        )

    @classmethod
    def restore(cls, data: str) -> "OutcomeLearner":
        state = _Outcomes.restore(data)
        model = cls.__new__(cls)
        model._choices, model._limit, model._decay = (
            state.choices,
            state.memory_limit,
            state.decay,
        )
        model._core = _core.Outcomes.restore(state)
        return model


class _Body(Physiology):
    """A live view that keeps the native owner alive after Character is released."""

    def __init__(self, core, profile):
        object.__setattr__(self, "_core", core)
        object.__setattr__(self, "profile", profile)

    def __setattr__(self, key, value):
        raise AttributeError("Update the character through advance, measure, cue or reset")

    def __reduce__(self):
        return Physiology, (self.profile,), self._core.body(True)

    def __getattr__(self, key):
        try:
            return self._core.body(key == "previous")[key]
        except KeyError:
            raise AttributeError(key) from None

    def reset(self, now=None):
        self._core.reset_body(now)

    def measure(self, sample, character):
        if character.physiology is not self:
            raise ValueError("Supply the character that owns this physiology")
        return character.measure(sample)

    def advance(self, now, demand=0.0, exertion=None, *, adjustment=0.0):
        if not valid(adjustment, -1, 1):
            raise ValueError("Invalid adjustment")
        _validate_body(demand, exertion)
        self._core.advance_profile(now, demand, exertion, adjustment)

    def cue(self, now, intensity, familiarity=0.0, tendency=0.0):
        if not (valid(intensity, -1, 1) and valid(familiarity, 0, 1) and valid(tendency, -1, 1)):
            raise ValueError("Invalid external cue")
        self._core.cue(now, intensity, familiarity, tendency)


class Character(_Owner, _Character):
    __doc__ = _Character.__doc__
    character_id = property(lambda self: self._character_id)
    personality = property(lambda self: self._personality)
    physiology = property(lambda self: self._physiology)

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
        adaptation: bool = False,
    ):
        if memory_limit is not None and (
            type(memory_limit) is not int or not 1 <= memory_limit <= maxsize
        ):
            raise ValueError("memory_limit must be a positive integer or None")
        if type(adaptation) is not bool:
            raise ValueError("Expected a boolean adaptation flag")
        self._core = _core.State(
            character_id,
            personality,
            bool(learning),
            memory_limit or 0,
            physiology,
            bool(recall_outcomes),
            _capacity(relationship_limit),
            adaptation,
        )
        self._character_id = character_id
        self._personality = personality
        if type(learning) is not bool or type(recall_outcomes) is not bool:
            self._invalid_flags = {
                name
                for name, value in (("learning", learning), ("recall_outcomes", recall_outcomes))
                if type(value) is not bool
            }
        self._physiology = _Body(self._core, physiology) if physiology is not None else None

    @property
    def learning(self):
        return self._core.learning

    @learning.setter
    def learning(self, enabled):
        self._core.learning = enabled
        if hasattr(self, "_invalid_flags"):
            self._invalid_flags.discard("learning")

    @property
    def recall_outcomes(self):
        return self._core.recall_outcomes

    @recall_outcomes.setter
    def recall_outcomes(self, enabled):
        self._core.recall_outcomes = enabled
        if hasattr(self, "_invalid_flags"):
            self._invalid_flags.discard("recall_outcomes")

    def save(self) -> bytes:
        if getattr(self, "_invalid_flags", False):
            raise ValueError("Snapshot learning and recall_outcomes flags must be boolean")
        return self._core.save()

    @classmethod
    def restore(cls, data: bytes) -> "Character":
        _check_revision(data)
        actor = cls.__new__(cls)
        actor._core = _core.State.restore(data)
        actor._character_id, actor._personality, profile, *_ = actor._core.configuration()
        actor._physiology = _Body(actor._core, profile) if profile else None
        return actor

    def inspect(self) -> CharacterState:
        return self._core.inspect()

    @property
    def experience_count(self) -> int:
        return self._core.count

    @property
    def memory(self) -> tuple[Experience, ...]:
        return self._core.memory()

    @property
    def latest(self) -> Experience | None:
        return self._core.latest()

    @property
    def goals(self) -> tuple[Goal, ...]:
        return self._core.goals()

    def set_goal(self, goal: Goal) -> None:
        if type(goal) is not Goal:
            raise TypeError("Expected a Goal")
        self._core.set_goal(goal)

    def update_goal(self, name: str, **changes) -> None:
        _identifier(name)
        if not changes:
            raise ValueError("Expected changes to an existing goal")
        try:
            update = Goal(name, **changes)
        except TypeError:
            if not any(goal.name == name for goal in self.goals):
                raise ValueError("Expected changes to an existing goal") from None
            raise
        self._core.update_goal(
            name,
            *(
                getattr(update, k) if k in changes else None
                for k in ("priority", "motivation", "progress", "active")
            ),
        )

    def remove_goal(self, name: str) -> None:
        _identifier(name)
        self._core.remove_goal(name)

    def restore_goals(self, data: str) -> None:
        state = _Character(self.character_id)
        state.restore_goals(data)
        self._core.replace_goals(state.goals)

    def interact(self, event: Interaction) -> bool:
        if type(event) is not Interaction:
            raise TypeError("Expected an Interaction")
        return self._core.interact(event)

    def relationship(self, other_id: str) -> Relationship:
        _identifier(other_id, self.character_id)
        return self._core.relationship(other_id)

    def forget_relationship(self, other_id: str) -> None:
        _identifier(other_id, self.character_id)
        self._core.forget_relationship(other_id)

    def save_relationships(self) -> str:
        capacity, last, ids, people = self._core.social()
        state = SocialMemory(None, capacity)
        state._last = last
        state._events = dict.fromkeys(ids)
        state.people = {r.other_id: r for r in people}
        return state.save(self.character_id)

    def restore_relationships(self, data: str) -> None:
        state = SocialMemory(None, 64)
        state.restore(data, self.character_id)
        self._core.import_social(state)

    def set_adaptation(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError("Expected a boolean adaptation flag")
        self._core.set_adaptation(enabled)

    def adaptation_at(self, label: str, time_seconds: float, danger: float = 0.5) -> Adaptation:
        _identifier(label)
        if type(time_seconds) not in (int, float) or not valid(danger, 0, 1):
            raise ValueError("Invalid adaptation time or danger")
        return self._core.adaptation_at(label, time_seconds, danger)

    def resolve_adaptation(self, event_id: int, time_seconds: float, adverse: bool) -> None:
        if (
            type(event_id) is not int
            or not 0 < event_id < 2**53
            or type(time_seconds) not in (int, float)
            or type(adverse) is not bool
        ):
            raise ValueError("Expected a pending adaptation ID, time and boolean outcome")
        self._core.resolve_adaptation(event_id, time_seconds, adverse)

    def reset_adaptation(self, label: str | None = None) -> None:
        if label is not None:
            _identifier(label)
        self._core.reset_adaptation(label)

    def save_adaptation(self) -> str:
        return json.dumps(self._core.adaptation(), allow_nan=False, separators=(",", ":"))

    def restore_adaptation(self, data: str) -> None:
        state = _Adaptation.restore(data)
        if self._core.adaptation()[1:] != (
            state.enabled,
            state.last_id,
            state.time,
            tuple(state.traces.items()),
        ):
            self._core.import_adaptation(state)

    def expectation(self, label: str, *, witnessed: bool = False) -> Expectation:
        return self._core.expectation(label, witnessed)

    def learn(
        self,
        label: str,
        adverse: bool,
        *,
        witnessed: bool = False,
        retention: float = 1.0,
        weight: float = 1.0,
    ) -> Expectation:
        if (
            not isinstance(label, str)
            or type(adverse) is not bool
            or type(witnessed) is not bool
            or not valid(retention, 0, 1)
            or not valid(weight, 0, 1)
        ):
            raise ValueError("Invalid binary observation")
        return self._core.learn(label, adverse, witnessed, retention, weight)

    def measure(self, sample: Measurement) -> tuple[Expectation, bool, Expectation] | None:
        if self.physiology is not None:
            if not isinstance(sample, Measurement):
                raise TypeError("Expected an external measurement")
            return self._core.measure(sample)

    def advance_physiology(
        self, now: float, demand: float = 0.0, exertion: float | None = None
    ) -> None:
        if self.physiology is not None:
            _validate_body(demand, exertion)
            self._core.advance_body(now, demand, exertion)

    def advance(
        self,
        time_seconds: float,
        recovery_rate: float = 1.0,
        *,
        demand: float = 0.0,
        physiological_demand: float | None = None,
        exertion: float | None = None,
    ) -> None:
        if self.physiology is not None:
            _validate_body(
                demand if physiological_demand is None else physiological_demand, exertion
            )
        self._core.advance(time_seconds, recovery_rate, demand, physiological_demand, exertion)

    def context(self, key: str, now: float, demand: float) -> tuple[float, float]:
        if not isinstance(key, str):
            raise ValueError("Invalid context observation")
        return self._core.context(key, now, demand)

    def emotion_at(self, time_seconds: float, *, recovery_rate: float = 1.0) -> Emotion:
        return self._core.emotion_at(time_seconds, recovery_rate)

    def respond(
        self, event: Experience, *, recall: bool = True, expectation: Expectation | None = None
    ) -> Decision:
        if not isinstance(event, Experience):
            raise TypeError("respond expects an Experience")
        if self.learning and expectation is not None:
            event = replace(event, external_prior=expectation)
        return self._core.respond(event, recall)

    def observe(self, experience: Experience) -> Emotion:
        if not isinstance(experience, Experience):
            raise TypeError("observe expects an Experience")
        return self._core.observe(experience)

    def respond_choice(
        self, event: Experience, learner: OutcomeLearner, *, influence: float
    ) -> Decision:
        if not valid(influence, 0, 1):
            raise ValueError("Expected influence in [0, 1]")
        if not isinstance(event, Experience) or not isinstance(learner, OutcomeLearner):
            raise TypeError("Expected an Experience and OutcomeLearner")
        return self._core.respond_choice(event, learner._core, influence)

    def receive(
        self, signal: SocialSignal, *, recall: bool = True, expectation: Expectation | None = None
    ) -> Decision | None:
        if not isinstance(signal, SocialSignal) or (
            expectation is not None and not isinstance(expectation, Expectation)
        ):
            raise TypeError("Expected a SocialSignal and optional Expectation")
        return self._core.receive(signal, recall, expectation)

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
        if not isinstance(decision, Decision) or type(explain) is not bool:
            raise ValueError("Expected a decision and boolean explanation flag")
        if other_id is not None:
            _identifier(other_id, self.character_id)
        if not isinstance(context, str) or not valid(influence, 0, 1):
            raise ValueError("Expected a named context and influence in [0, 1]")
        if learner is not None and not isinstance(learner, OutcomeLearner):
            raise TypeError("Expected an OutcomeLearner")
        if type(actions) not in (list, tuple):
            if isinstance(actions, (Set, str, bytes)):
                raise TypeError("Supply actions in tie-breaking order")
            actions = tuple(actions)
        return self._core.evaluate(
            decision,
            actions,
            learner._core if learner else None,
            context,
            influence,
            explain,
            other_id,
        )

    def _replay_options(self):
        *_, limit, capacity, enabled = self._core.configuration()
        return limit, capacity, enabled


def _validate_body(demand, exertion):
    if not valid(demand, 0, 1) or (exertion is not None and not valid(exertion, 0, 1)):
        raise ValueError("Invalid demand or exertion")


for _adapter, _reference in ((Character, _Character), (OutcomeLearner, _Outcomes)):
    for _name, _method in vars(_adapter).items():
        if not _name.startswith("_") and callable(_method):
            _method.__doc__ = getattr(_reference, _name).__doc__
