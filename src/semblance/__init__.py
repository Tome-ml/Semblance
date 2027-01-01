"""Online choice prediction and optional character simulation for games."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from ._backend import _restore_action as _restore_action
from ._backend import _restore_owner as _restore_owner
from ._backend import _select

if TYPE_CHECKING:
    from .adaptation import Adaptation as Adaptation
    from .agent import Agent as Agent
    from .agent import Observation as Observation
    from .appraisal import Appraisal as Appraisal
    from .batch import ActionRequest as ActionRequest
    from .batch import evaluate_batch as evaluate_batch
    from .character import BodyState as BodyState
    from .character import Character as Character
    from .character import CharacterState as CharacterState
    from .decisions import Action as Action
    from .decisions import ActionEvaluation as ActionEvaluation
    from .decisions import ActionScore as ActionScore
    from .decisions import Decision as Decision
    from .decisions import Goal as Goal
    from .decisions import GoalContribution as GoalContribution
    from .decisions import Performance as Performance
    from .decisions import SocialContribution as SocialContribution
    from .decisions import performance as performance
    from .emotion import Emotion as Emotion
    from .learning.expectations import Expectation as Expectation
    from .learning.outcomes import Forecast as Forecast
    from .learning.outcomes import OutcomeLearner as OutcomeLearner
    from .learning.preferences import Preference as Preference
    from .learning.preferences import PreferenceLearner as PreferenceLearner
    from .memory import Experience as Experience
    from .memory import SocialSignal as SocialSignal
    from .personality import Personality as Personality
    from .physiology import Measurement as Measurement
    from .physiology import Physiology as Physiology
    from .physiology import Profile as Profile
    from .ranking import Ranking as Ranking
    from .ranking import UtilityScore as UtilityScore
    from .ranking import evaluate_actions as evaluate_actions
    from .social import Interaction as Interaction
    from .social import Relationship as Relationship

# Keep the published pickle paths independent of the selected backend
_restore_action.__module__ = _restore_owner.__module__ = __name__

_EXPORTS = {
    "Agent": ".agent",
    "Observation": ".agent",
    "evaluate_actions": ".ranking",
    "Ranking": ".ranking",
    "UtilityScore": ".ranking",
    "ActionRequest": ".batch",
    "evaluate_batch": ".batch",
    "BodyState": ".character",
    "Character": ".character",
    "CharacterState": ".character",
    "Adaptation": ".adaptation",
    "Personality": ".personality",
    "Experience": ".memory",
    "Emotion": ".emotion",
    "Appraisal": ".appraisal",
    "Decision": ".decisions",
    "Goal": ".decisions",
    "GoalContribution": ".decisions",
    "Action": ".decisions",
    "ActionScore": ".decisions",
    "ActionEvaluation": ".decisions",
    "SocialSignal": ".memory",
    "Interaction": ".social",
    "Relationship": ".social",
    "SocialContribution": ".decisions",
    "Expectation": ".learning.expectations",
    "Preference": ".learning.preferences",
    "PreferenceLearner": ".learning.preferences",
    "Forecast": ".learning.outcomes",
    "OutcomeLearner": ".learning.outcomes",
    "Measurement": ".physiology",
    "Physiology": ".physiology",
    "Profile": ".physiology",
    "Performance": ".decisions",
    "performance": ".decisions",
}
# Type checkers resolve wildcard imports from the explicit re-exports above
if not TYPE_CHECKING:
    __all__ = ["backend", *_EXPORTS]


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = globals()[name] = getattr(_import_module(module, __name__), name)
    return value


def __dir__():
    return sorted(globals().keys() | _EXPORTS.keys())


# The extension imports Forecast during initialization
backend = _select()
if backend == "native":
    _EXPORTS.update(
        Agent="._native_agent",
        Action="._native",
        Character="._native",
        OutcomeLearner=".learning._native",
    )
