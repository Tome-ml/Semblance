import unittest
from dataclasses import replace
from itertools import product

from semblance import Appraisal, Emotion, Personality, Physiology, performance


class TaskPerformance(unittest.TestCase):
    def test_pressure_moderators(self):
        a = Appraisal(0.4, 0.7, 0, 0, 0.6)
        e = Emotion(fear=0.4, distress=0.6, arousal=0.9)
        inputs = dict(
            traits=Personality(),
            appraisal=a,
            emotion=e,
            proficiency=0.5,
            resilience=0.5,
            pressure=0.6,
        )
        base = performance(**inputs)
        for change in (
            dict(pressure=0),
            dict(proficiency=0.9),
            dict(resilience=0.9),
            dict(appraisal=replace(a, familiarity=0.9)),
            dict(traits=Personality(agency=0.9)),
            dict(expectation=-0.5),
        ):
            result = performance(**(inputs | change))
            self.assertLess(base.motor_stability, result.motor_stability)
            self.assertGreater(base.latency_cost, result.latency_cost)
        cautious = performance(**(inputs | {"traits": Personality(caution=0.9)}))
        self.assertEqual(cautious.motor_stability, base.motor_stability)
        self.assertGreater(cautious.latency_cost, base.latency_cost)
        rested = performance(Personality(), replace(a, danger=0), Emotion(arousal=1), 0.5, 0.5, 0)
        self.assertEqual(tuple(vars(rested).values()), (0, 1, 1, 0))

    def test_limits(self):
        body = Physiology()
        body.advance(0)
        body.advance(120, 1, 1)
        for p, r, u, f, c, load, ease in product((0.0, 1.0), repeat=7):
            a = Appraisal(c, u, f, 0, load)
            e = Emotion(arousal=load, fear=load, distress=load, anger=load)
            result = performance(Personality(agency=c), a, e, p, r, load, 1 - 2 * ease, body)
            self.assertTrue(all(0 <= v <= 1 for v in vars(result).values()))
        for bad in (True, False, -0.1, 1.1, float("nan"), float("inf")):
            self.assertRaises(ValueError, performance, Personality(), a, e, bad, 0.5, 0.5)
