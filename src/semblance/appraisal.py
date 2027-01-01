from dataclasses import dataclass

from .emotion import _unit
from .physiology import _RESPONSE

_DANGER_GAIN = 0.3
_UNCERTAINTY_GAIN = 0.2
_HABITUATION_DISCOUNT = 0.25

_CUE_CONTROL = 0.65
_AGENCY_CONTROL = 0.35
_HARM_PENALTY = 0.2
_CUE_UNCERTAINTY = 0.5
_PRIOR_UNCERTAINTY = 0.3
_NOVELTY_UNCERTAINTY = 0.2
_CAUTION_EFFECT = 0.4
_PRIOR_DANGER = 0.5
_REMEMBERED_DANGER = 0.35


@dataclass(frozen=True)
class Appraisal:
    control: float
    uncertainty: float
    familiarity: float
    remembered_adversity: float
    danger: float
    outcome_support: float = 0.0
    expected_consequence: float = 0.0

    def gain(self, *, arousal=False):
        habituation = self.familiarity
        if arousal:
            # Only observed harm offsets habituation in the arousal response
            habituation = max(0.0, habituation + min(0.0, self.expected_consequence))
        return (
            1
            + _DANGER_GAIN * self.danger
            + _UNCERTAINTY_GAIN * self.uncertainty
            - _HABITUATION_DISCOUNT * (habituation - self.remembered_adversity)
        )


def appraise(event, traits, prior, history, body, expectation, adaptation=None):
    count, impact, evidence, feeling = history
    familiarity = count / (1 + count)
    # Past feelings affect perceived danger but add no outcome evidence
    remembered = (impact + feeling / (1 + count)) / (1 + evidence)
    control = _unit(
        _CUE_CONTROL * event.control
        + _AGENCY_CONTROL * traits.agency
        - _HARM_PENALTY * (impact / (1 + evidence))
    )
    # Divide by the uniform prior's standard deviation to normalize uncertainty
    uncertainty = _unit(
        _CUE_UNCERTAINTY * event.uncertainty
        + _PRIOR_UNCERTAINTY * prior.uncertainty * 12**0.5
        + _NOVELTY_UNCERTAINTY * (1 - familiarity)
    )
    if body is not None:
        cue = event._cue()
        # Use the load before this cue to avoid counting it twice
        load = 0.5 * (body.acute + body.strain)
        shift = body.profile.coupling * cue * load * (1 - control)
        control, uncertainty = _unit(control - shift), _unit(uncertainty + shift)
        if cue:
            body.context = event.label
            response = expectation(_RESPONSE + event.label)
            body.cue(event.time_seconds, cue, familiarity, response.influence)
    cue_danger = adaptation.apply(event) if adaptation else event.danger
    danger = _unit(
        cue_danger
        * (
            1
            + _CAUTION_EFFECT * (traits.caution - control)
            + _PRIOR_DANGER * (prior.probability - 0.5)
        )
        + _REMEMBERED_DANGER * remembered
    )
    return Appraisal(
        control,
        uncertainty,
        familiarity,
        remembered,
        danger,
        evidence / (1 + evidence),
        -impact / (1 + evidence),
    )
