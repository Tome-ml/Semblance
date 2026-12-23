"""All time values use seconds"""

from dataclasses import dataclass
from math import exp, isfinite, log
from random import Random

from .emotion import _unit as unit

LN2 = log(2)


def valid(x, lo, hi):
    return type(x) in (float, int) and lo <= x <= hi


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
        # Separate seeds keep personality draws independent of physiology
        rng = Random("physiology/" + identity)
        return cls(
            rng.uniform(0.04, 0.12),
            rng.uniform(0.8, 1.2),
            recovery=rng.uniform(0.9, 1.1) * cls.recovery,
        )


class Physiology:
    """Exertion is independent of demand and None means unobserved"""

    def __init__(self, profile=Profile()):
        self.profile = profile
        self.reset()

    def reset(self, now=None):
        if now is not None and not isfinite(now):
            raise ValueError("Invalid time")
        self.time = now
        self.acute = self.strain = self.peak = self.demand = 0.0
        self.exertion = None
        self.context = None
        self.pending = None
        self.previous = {}
        self.last_sample = None

    def measure(self, sample, character):
        """Recovery estimates need a minute of independently observed uninterrupted rest"""
        if not isinstance(sample, Measurement):
            raise TypeError("Expected an external measurement")
        t, key = sample.time, sample.context
        if (self.last_sample is not None and t <= self.last_sample) or (
            self.time is not None and t < self.time
        ):
            return
        pending = self.pending
        independent = sample.independent and not sample.contaminated
        if independent:
            character.advance(t)
        self.pending = None
        self.last_sample = t
        if not independent:
            return
        if sample.followup:
            if pending is None or pending.context != key or not 59 <= t - pending.time <= 61:
                return
            label = "physiology/recovery/" + key
            adverse = sample.excess > pending.excess / 2
        else:
            if sample.excess < 0.05:
                return
            self.pending = sample
            prior = self.previous.get(key)
            if prior is None and len(self.previous) >= 64:
                del self.previous[next(iter(self.previous))]
            self.previous[key] = sample
            if prior is None or t - prior.time <= 61 or abs(sample.excess - prior.excess) < 0.05:
                return
            label = "physiology/response/" + key
            adverse = sample.excess > prior.excess
        prediction = character.expectation(label)
        posterior = character.learn(label, adverse, retention=0.95)
        return prediction, adverse, posterior

    @property
    def activation(self):
        rest = self.profile.resting
        return 1 - (1 - rest) * (1 - self.acute) * (1 - (self.exertion or 0))

    @property
    def recovered(self):
        return 1 - self.acute / self.peak if self.peak else 1.0

    def advance(self, now, demand=0.0, exertion=None, *, adjustment=0.0):
        """Inputs describe the interval ending now"""
        if (
            not isfinite(now)
            or not valid(demand, 0, 1)
            or not valid(adjustment, -1, 1)
            or exertion is not None
            and not valid(exertion, 0, 1)
        ):
            raise ValueError("Invalid demand, time or adaptation")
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
        half = p.onset if rising else p.recovery * (1 + 0.2 * adjustment)
        k, j = LN2 / half, LN2 / p.strain
        a, b = exp(-k * dt), exp(-j * dt)
        # Equal rates require the limiting form of the convolution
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
        if not (valid(intensity, -1, 1) and valid(familiarity, 0, 1) and valid(tendency, -1, 1)):
            raise ValueError("Invalid external cue")
        if self.time != now:
            self.advance(now)
        if not intensity:
            return
        self.pending = None
        if intensity < 0:
            self.acute *= 1 + intensity
        else:
            pulse = intensity * self.profile.sensitivity * (1 + 0.2 * familiarity * tendency)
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
    """Measure excess above baseline as a fraction of instrument range"""

    time: float
    context: str
    excess: float
    independent: bool = False
    contaminated: bool = False
    followup: bool = False

    def __post_init__(self):
        if (
            not isfinite(self.time)
            or not valid(self.excess, 0, 1)
            or not isinstance(self.context, str)
            or not 0 < len(self.context) <= 64
            or any(
                type(flag) is not bool
                for flag in (self.independent, self.contaminated, self.followup)
            )
        ):
            raise ValueError("Invalid physiological measurement")
