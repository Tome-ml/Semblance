from dataclasses import dataclass

from ._validation import _finite

_DEMAND_HALF_LIFE = 12
_VALENCE_LOAD = 0.45
_MAX_VALENCE_LOAD = 0.8
_AROUSAL_LOAD = 0.85
_FEAR_LOAD = 0.22
_FEAR_VULNERABILITY = 0.55
_DISTRESS_LOAD = 0.18
_DISTRESS_VULNERABILITY = 0.52
_PRIOR_GAIN = 0.4
_RESPONSE_RATE = 0.4


def _unit(value: float) -> float:
    if value <= 0.0:
        return 0.0
    return value if value < 1.0 else 1.0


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
        if (
            not _finite(time_seconds)
            or type(recovery_rate) not in (int, float)
            or not 0 <= recovery_rate <= 1
        ):
            raise ValueError("Expected finite time and a recovery rate between zero and one")
        if self._emotion_time is None:
            return self._emotion
        elapsed = float(time_seconds) - self._emotion_time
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
        drive = demand * traits.arousal_sensitivity / _DEMAND_HALF_LIFE
        if drive and self._emotion_time is not None and time_seconds > self._emotion_time:
            dt = float(time_seconds) - self._emotion_time
            rate = recovery_rate / traits.recovery_half_life_seconds + drive
            retained = 0.5 ** (dt * rate)
            load = (1 - retained) * drive / rate
            e = self._emotion
            vulnerability = (1 + traits.caution - traits.agency) / 2
            state = Emotion(
                e.valence * retained
                - load * min(_MAX_VALENCE_LOAD, _VALENCE_LOAD * traits.valence_sensitivity),
                e.arousal * retained + load * _AROUSAL_LOAD,
                e.fear * retained + load * (_FEAR_LOAD + _FEAR_VULNERABILITY * vulnerability),
                state.anger,
                e.distress * retained
                + load * (_DISTRESS_LOAD + _DISTRESS_VULNERABILITY * vulnerability),
            )
        self._emotion = state
        self._emotion_time = time_seconds

    @staticmethod
    def _arousal(current, impulse):
        if impulse > 0:
            impulse = min(1.0, impulse) * (1 - current)
        return _unit(current + impulse)

    def respond(self, experience, before, appraisal, prior):
        scale = 1 + _PRIOR_GAIN * (prior.probability - 0.5) if prior is not None else 1.0
        scale *= experience.weight
        gain = appraisal.gain() if appraisal else 1.0
        valence = (
            before.valence
            + float(experience.valence_delta) * self.personality.valence_sensitivity * (scale * gain)
        )
        if appraisal and experience.arousal_delta > 0:
            gain = appraisal.gain(arousal=True)
        arousal = self._arousal(
            before.arousal,
            float(experience.arousal_delta) * self.personality.arousal_sensitivity * (scale * gain),
        )
        valence = max(-1.0, min(1.0, valence))
        fear, anger, distress = before.fear, before.anger, before.distress
        if appraisal:
            negative = max(0.0, -valence)
            control = appraisal.control
            blend = _RESPONSE_RATE * experience.weight
            fear = (1 - blend) * fear + blend * appraisal.danger * (
                1 - control + arousal + appraisal.uncertainty
            ) / 3
            anger = (1 - blend) * anger + blend * negative * control * arousal
            distress = (1 - blend) * distress + blend * negative * (1 - control)
        self._emotion = Emotion(valence, arousal, fear, anger, distress)
        self._emotion_time = experience.time_seconds
        return self._emotion
