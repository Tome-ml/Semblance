from dataclasses import dataclass

from .emotion import _unit

_SOCIAL_STIMULUS = {"alarm": 0.55, "ambiguity": 0.1, "reassurance": -0.25}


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
            # Only observed harm can offset habituation to a familiar cue
            habituation = max(0.0, habituation + min(0.0, self.expected_consequence))
        return (
            1
            + 0.3 * self.danger
            + 0.2 * self.uncertainty
            - 0.25 * (habituation - self.remembered_adversity)
        )


def appraise(event, traits, prior, history, body, expectation, adaptation=None):
    count, impact, evidence, feeling = history
    familiarity = count / (1 + count)
    # Past feelings shape perceived danger but only observed consequences change confidence
    remembered = (impact + feeling / (1 + count)) / (1 + evidence)
    control = _unit(0.65 * event.control + 0.35 * traits.agency - 0.2 * (impact / (1 + evidence)))
    # The uniform prior has variance one twelfth
    uncertainty = _unit(
        0.5 * event.uncertainty + 0.3 * prior.uncertainty * 12**0.5 + 0.2 * (1 - familiarity)
    )
    if body is not None:
        cue = event.danger if event.stimulus is None else event.stimulus
        if event.signal:
            cue = _SOCIAL_STIMULUS[event.signal.expression] * event.weight
        # Using the updated load would count the cue twice
        load = 0.5 * (body.acute + body.strain)
        shift = body.profile.coupling * cue * load * (1 - control)
        control, uncertainty = _unit(control - shift), _unit(uncertainty + shift)
        if cue:
            body.context = event.label
            response = expectation("physiology/response/" + event.label)
            body.cue(event.time_seconds, cue, familiarity, response.influence)
    cue_danger = adaptation.apply(event) if adaptation else event.danger
    danger = _unit(
        cue_danger * (1 + 0.4 * (traits.caution - control) + 0.5 * (prior.probability - 0.5))
        + 0.35 * remembered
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
