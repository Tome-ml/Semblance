"""All times are in seconds."""

from dataclasses import dataclass
from math import exp, isfinite, log
from random import Random

from ._snapshot import _finite, _text
from .emotion import _unit as unit

LN2 = log(2)
_RECOVERY = "physiology/recovery/"
_RESPONSE = "physiology/response/"
_MEASUREMENT_PREFIXES = (_RECOVERY, _RESPONSE)
_SAMPLE_LIMIT = 64
_MIN_EXCESS = 0.05
_MIN_CHANGE = 0.05
_FOLLOWUP_START = 59
_FOLLOWUP_END = 61
_MEASUREMENT_RETENTION = 0.95
_RECOVERY_ADJUSTMENT = 0.2
_RESPONSE_ADJUSTMENT = 0.2


def valid(x, lo, hi):
    return (type(x) is float or _finite(x)) and lo <= x <= hi


@dataclass(frozen=True)
class Profile:
    resting: float = 0.08
    sensitivity: float = 1.0
    onset: float = 15.0
    recovery: float = 60.0
    strain: float = 90.0
    physical: float = 40.0
    coupling: float = 0.10

    def __post_init__(self):
        if not (
            valid(self.resting, 0, 0.5)
            and valid(self.sensitivity, 0.25, 2)
            and valid(self.coupling, 0, 0.2)
            and all(
                valid(x, 1, 600) for x in (self.onset, self.recovery, self.strain, self.physical)
            )
        ):
            raise ValueError("Invalid physiological profile")

    @classmethod
    def individual(cls, identity):
        # Keep physiology draws independent of personality draws
        rng = Random("physiology/" + identity)
        return cls(
            rng.uniform(0.04, 0.12),
            rng.uniform(0.8, 1.2),
            recovery=rng.uniform(0.9, 1.1) * cls.recovery,
        )


def _valid_context(key):
    return _text(key) and 1 <= len(key) <= 64


def _validate_body(now, demand, exertion):
    if (
        not _finite(now)
        or not valid(demand, 0, 1)
        or (exertion is not None and not valid(exertion, 0, 1))
    ):
        raise ValueError("Invalid physiological time, demand or exertion")


class Physiology:
    """Demand and exertion are independent. None means exertion was unobserved."""

    def __init__(self, profile=Profile()):
        self.profile = profile
        self.reset()

    def reset(self, now=None):
        if now is not None and not _finite(now):
            raise ValueError("Invalid time")
        self.time = now
        self.acute = self.strain = self.peak = self.demand = 0.0
        self.exertion = None
        self.context = None
        self.pending = None
        self.previous = {}
        self.last_sample = None

    def measure(self, sample, character):
        """Estimate recovery from independent samples taken 59 to 61 seconds apart at rest."""
        if not isinstance(sample, Measurement):
            raise TypeError("Expected an external measurement")
        t, key = sample.time, sample.context
        if (self.last_sample is not None and t <= self.last_sample) or (
            self.time is not None and t < self.time
        ):
            return
        independent = sample.independent and not sample.contaminated
        label = None
        if independent:
            if sample.followup:
                pending = self.pending
                if (
                    pending
                    and pending.context == key
                    and _FOLLOWUP_START <= t - pending.time <= _FOLLOWUP_END
                ):
                    label = _RECOVERY + key
                    adverse = sample.excess > pending.excess / 2
            elif sample.excess >= _MIN_EXCESS:
                prior = self.previous.get(key)
                if (
                    prior
                    and t - prior.time > _FOLLOWUP_END
                    and abs(sample.excess - prior.excess) >= _MIN_CHANGE
                ):
                    label = _RESPONSE + key
                    adverse = sample.excess > prior.excess
            # Reject overflow before consuming the sample or advancing either clock
            if label:
                prediction = character._measurement_prior(label)
                posterior = prediction.updated(adverse, _MEASUREMENT_RETENTION, 1.0)
            character.advance(t)
        self.last_sample = t
        self.pending = None
        if independent and not sample.followup and sample.excess >= _MIN_EXCESS:
            self.pending = sample
            if key not in self.previous and len(self.previous) >= _SAMPLE_LIMIT:
                del self.previous[next(iter(self.previous))]
            self.previous[key] = sample
        if label is None:
            return
        if character.learning:
            character._measurements[label] = posterior
        return prediction, adverse, posterior if character.learning else prediction

    @property
    def activation(self):
        rest = self.profile.resting
        return 1 - (1 - rest) * (1 - self.acute) * (1 - (self.exertion or 0))

    @property
    def recovered(self):
        return 1 - self.acute / self.peak if self.peak else 1.0

    def advance(self, now, demand=0.0, exertion=None, *, adjustment=0.0):
        """Apply demand and exertion over the elapsed interval. An earlier time resets the body."""
        _validate_body(now, demand, exertion)
        if not valid(adjustment, -1, 1):
            raise ValueError("Invalid adjustment")
        if self.time is None or now < self.time:
            return self.reset(now)
        dt = now - self.time
        self.time = now
        if demand or exertion:
            self.pending = None
        if not dt:
            return
        if not isfinite(dt):
            return self.reset(now)
        p = self.profile
        self.demand = demand
        target = unit(demand * p.sensitivity)
        rising = target > self.acute
        half = p.onset if rising else p.recovery * (1 + _RECOVERY_ADJUSTMENT * adjustment)
        k, j = LN2 / half, LN2 / p.strain
        a, b = exp(-k * dt), exp(-j * dt)
        # Use the convolution limit to avoid cancellation when rates nearly coincide
        cross = j * dt * b if abs(k - j) < 1e-10 else j * (a - b) / (j - k)
        self.strain = unit(target + (self.strain - target) * b + (self.acute - target) * cross)
        self.acute = unit(target + (self.acute - target) * a)
        if rising:
            self.peak = self.acute
        if exertion is not None:
            exertion = unit(
                exertion + ((self.exertion or 0) - exertion) * exp(-LN2 * dt / p.physical)
            )
        self.exertion = exertion

    def cue(self, now, intensity, familiarity=0.0, tendency=0.0):
        if not (
            _finite(now)
            and valid(intensity, -1, 1)
            and valid(familiarity, 0, 1)
            and valid(tendency, -1, 1)
        ):
            raise ValueError("Invalid external cue")
        if self.time != now:
            self.advance(now)
        if not intensity:
            return
        self.pending = None
        if intensity < 0:
            self.acute *= 1 + intensity
        else:
            pulse = (
                intensity
                * self.profile.sensitivity
                * (1 + _RESPONSE_ADJUSTMENT * familiarity * tendency)
            )
            if pulse > self.acute:
                self.acute = self.peak = unit(pulse)

    def snapshot(self):
        return dict(
            activation=self.activation,
            resting=self.profile.resting,
            acute=self.acute,
            strain=self.strain,
            recovery=self.recovered,
            exertion=self.exertion,
            demand=self.demand,
        )


@dataclass(frozen=True)
class Measurement:
    """Excess above baseline as a fraction of the instrument range, from 0 to 1."""

    time: float
    context: str
    excess: float
    independent: bool = False
    contaminated: bool = False
    followup: bool = False

    def __post_init__(self):
        if (
            not _finite(self.time)
            or not valid(self.excess, 0, 1)
            or not _valid_context(self.context)
            or any(
                type(flag) is not bool
                for flag in (self.independent, self.contaminated, self.followup)
            )
        ):
            raise ValueError("Invalid physiological measurement")
