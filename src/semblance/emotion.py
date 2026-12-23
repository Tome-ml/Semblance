from dataclasses import dataclass
from math import isfinite


def _unit(value: float) -> float:
    return max(0.0, min(1.0, value))


@dataclass(frozen=True)
class Emotion:
    valence: float = 0.0
    arousal: float = 0.0
    fear: float = 0.0
    anger: float = 0.0
    distress: float = 0.0

    @property
    def composure(self) -> float:
        return 1 - (self.fear + self.anger + self.distress + self.arousal) / 4


class EmotionalState:
    def __init__(self, traits):
        self.personality = traits
        self._emotion = Emotion()
        self._emotion_time = None

    def emotion_at(self, time_seconds: float, *, recovery_rate: float = 1.0) -> Emotion:
        if not isfinite(time_seconds) or not 0 <= recovery_rate <= 1:
            raise ValueError("Expected finite time and a recovery rate between zero and one")
        if self._emotion_time is None:
            return self._emotion
        elapsed = time_seconds - self._emotion_time
        if elapsed < 0:
            raise ValueError("Time cannot precede the last observation")
        if elapsed == 0 or recovery_rate == 0:
            return self._emotion
        remaining = 0.5 ** (elapsed * recovery_rate / self.personality.recovery_half_life_seconds)
        e = self._emotion
        return Emotion(
            e.valence * remaining,
            e.arousal * remaining,
            e.fear * remaining,
            e.anger * remaining,
            e.distress * remaining,
        )

    def advance(self, time_seconds, recovery_rate, demand, state):
        traits = self.personality
        drive = demand * traits.arousal_sensitivity / 12
        if drive and self._emotion_time is not None and time_seconds > self._emotion_time:
            dt = time_seconds - self._emotion_time
            rate = recovery_rate / traits.recovery_half_life_seconds + drive
            retained = 0.5 ** (dt * rate)
            load = (1 - retained) * drive / rate
            e = self._emotion
            vulnerability = (1 + traits.caution - traits.agency) / 2
            state = Emotion(
                e.valence * retained - load * min(0.8, 0.45 * traits.valence_sensitivity),
                e.arousal * retained + load * 0.85,
                e.fear * retained + load * (0.22 + 0.55 * vulnerability),
                state.anger,
                e.distress * retained + load * (0.18 + 0.52 * vulnerability),
            )
        self._emotion = state
        self._emotion_time = time_seconds

    def respond(self, experience, before, appraisal, prior):
        scale = 1 + 0.4 * (prior.probability - 0.5) if prior is not None else 1.0
        if appraisal:
            scale *= (
                1
                + 0.3 * appraisal.danger
                + 0.2 * appraisal.uncertainty
                - 0.25 * appraisal.familiarity
            )
        scale *= experience.weight
        valence = (
            before.valence + experience.valence_delta * self.personality.valence_sensitivity * scale
        )
        arousal = (
            before.arousal + experience.arousal_delta * self.personality.arousal_sensitivity * scale
        )
        valence, arousal = max(-1.0, min(1.0, valence)), _unit(arousal)
        fear, anger, distress = before.fear, before.anger, before.distress
        if appraisal:
            negative = max(0.0, -valence)
            control = appraisal.control
            blend = 0.4 * experience.weight
            fear = (1 - blend) * fear + blend * appraisal.danger * (
                1 - control + arousal + appraisal.uncertainty
            ) / 3
            anger = (1 - blend) * anger + blend * negative * control * arousal
            distress = (1 - blend) * distress + blend * negative * (1 - control)
        self._emotion = Emotion(valence, arousal, fear, anger, distress)
        self._emotion_time = experience.time_seconds
        return self._emotion
