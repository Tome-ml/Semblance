from .emotion import _unit
from .memory import Experience, _remember

CUES = {
    "alarm": (-1, -0.16, 0.20, 0.55, 0.7),
    "reassurance": (1, 0.12, -0.16, 0.0, 0.1),
    "ambiguity": (0, -0.04, 0.06, 0.10, 1.0),
}


class SocialMemory:
    def __init__(self, limit):
        self.limit = limit
        self._received: dict[str, None] = {}
        self._relationships: dict[str, tuple[float, float, float]] = {}
        self._social_load = 0.0
        self._social_time = None

    def seen(self, event_id):
        return event_id in self._received

    def interpret(self, signal, traits, before, recall, expectation):
        now = signal.time_seconds
        _remember(self._received, signal.event_id, None, self.limit)
        elapsed = now - self._social_time if self._social_time is not None else 0
        load = self._social_load * 0.5 ** (elapsed / 20)
        susceptibility = traits.social_susceptibility
        trust = conflict = 0.0
        cue, valence, arousal, danger, uncertainty = CUES[signal.expression]
        if recall:
            when, strength, balance = self._relationships.get(signal.source, (now, 0, 0))
            decay = 0.5 ** ((now - when) / 120)
            strength, balance = strength * decay, balance * decay
            familiarity = strength / (2 + strength)
            agreement = cue * balance / (1 + strength)
            conflict = max(0.0, -agreement)
            if cue > 0:
                trust = max(0.0, agreement) * familiarity * traits.affiliation
            susceptibility = _unit(
                susceptibility * (1 + 0.3 * agreement - 0.12 * familiarity + 0.22 * trust)
            )
        if expectation and cue:
            susceptibility = _unit(susceptibility * (1 - 0.25 * cue * expectation.influence))
        weight = signal.intensity * susceptibility * (1 - load)
        if weight < 0.01:
            return None
        if recall:
            relationship = (now, strength + signal.intensity, balance + cue * signal.intensity)
            _remember(self._relationships, signal.source, relationship, min(64, self.limit or 64))
        self._social_load, self._social_time = load + weight, now
        valence *= 1 - max(0, before.valence if valence > 0 else -before.valence)
        if arousal < 0:
            arousal *= before.arousal
        return Experience(
            now,
            "social " + signal.expression,
            valence,
            arousal,
            uncertainty=_unit(0.5 + weight * (uncertainty - 0.5 + 0.22 * conflict - 0.14 * trust)),
            control=0.5 + 0.12 * trust * weight,
            danger=danger * weight,
            weight=weight,
            signal=signal,
            external_prior=expectation,
            other_id=signal.source,
        )
