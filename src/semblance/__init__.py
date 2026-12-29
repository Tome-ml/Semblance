from typing import TYPE_CHECKING

from ._backend import _restore_action as _restore_action
from ._backend import _restore_owner as _restore_owner
from ._backend import _select
from .actions import (
    Action,
    ActionEvaluation,
    ActionScore,
    Goal,
    GoalContribution,
    SocialContribution,
)
from .adaptation import Adaptation
from .appraisal import Appraisal
from .character import BodyState, Character, CharacterState
from .decisions import Decision, Performance, performance
from .emotion import Emotion
from .learning.expectations import Expectation
from .learning.outcomes import Forecast, OutcomeLearner
from .learning.preferences import Preference, PreferenceLearner
from .memory import Experience, SocialSignal
from .personality import Personality
from .physiology import Measurement, Physiology, Profile
from .social import Interaction, Relationship

# Nanobind needs these record types before it can register the native classes
backend = _select()
if not TYPE_CHECKING and backend == "native":
    from ._native import Action, Character, OutcomeLearner

from .batch import ActionRequest, evaluate_batch  # noqa: E402

# Keep pickle paths readable by older installations
ActionRequest.__module__ = evaluate_batch.__module__ = __name__
_restore_action.__module__ = _restore_owner.__module__ = __name__

__all__ = [
    "backend",
    "ActionRequest",
    "evaluate_batch",
    "BodyState",
    "Character",
    "CharacterState",
    "Adaptation",
    "Personality",
    "Experience",
    "Emotion",
    "Appraisal",
    "Decision",
    "Goal",
    "GoalContribution",
    "Action",
    "ActionScore",
    "ActionEvaluation",
    "SocialSignal",
    "Interaction",
    "Relationship",
    "SocialContribution",
    "Expectation",
    "Preference",
    "PreferenceLearner",
    "Forecast",
    "OutcomeLearner",
    "Measurement",
    "Physiology",
    "Profile",
    "Performance",
    "performance",
]
