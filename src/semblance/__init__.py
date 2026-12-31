from typing import TYPE_CHECKING

from ._backend import _restore_action as _restore_action
from ._backend import _restore_owner as _restore_owner
from ._backend import _select
from .learning.expectations import Expectation
from .learning.outcomes import Forecast, OutcomeLearner
from .learning.preferences import Preference, PreferenceLearner

if TYPE_CHECKING:
    from .actions import (
        Action,
        ActionEvaluation,
        ActionScore,
        Goal,
        GoalContribution,
        SocialContribution,
    )
    from .adaptation import Adaptation
    from .agent import Agent, Observation
    from .appraisal import Appraisal
    from .batch import ActionRequest, evaluate_batch
    from .character import BodyState, Character, CharacterState
    from .decisions import Decision, Performance, performance
    from .emotion import Emotion
    from .memory import Experience, SocialSignal
    from .personality import Personality
    from .physiology import Measurement, Physiology, Profile
    from .ranking import Ranking, UtilityScore, evaluate_actions
    from .social import Interaction, Relationship

backend = _select()
if not TYPE_CHECKING and backend == "native":
    from .learning._native import OutcomeLearner

_restore_action.__module__ = _restore_owner.__module__ = __name__

__all__ = [
    "backend",
    "Agent",
    "Observation",
    "evaluate_actions",
    "Ranking",
    "UtilityScore",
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


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    if name == "Agent" and backend == "native":
        from . import _native_agent as module
    elif name in ("Agent", "Observation"):
        from . import agent as module
    elif name in ("ActionRequest", "evaluate_batch"):
        from . import batch as module
    elif name in ("evaluate_actions", "Ranking", "UtilityScore"):
        from . import ranking as module
    elif backend == "native" and name in ("Character", "Action"):
        from . import _native as module
    elif name in ("BodyState", "Character", "CharacterState"):
        from . import character as module
    elif name in ("Experience", "SocialSignal"):
        from . import memory as module
    elif name == "Personality":
        from . import personality as module
    elif name in ("Measurement", "Physiology", "Profile"):
        from . import physiology as module
    elif name in ("Interaction", "Relationship"):
        from . import social as module
    elif name == "Adaptation":
        from . import adaptation as module
    elif name == "Appraisal":
        from . import appraisal as module
    elif name == "Emotion":
        from . import emotion as module
    else:
        from . import decisions as module

    value = globals()[name] = getattr(module, name)
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
