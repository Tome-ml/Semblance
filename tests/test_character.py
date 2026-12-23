import unittest
from dataclasses import replace

from semblance import (
    Character,
    Expectation,
    Experience,
    Measurement,
    Personality,
    Physiology,
    PreferenceLearner,
    Profile,
    SocialSignal,
)


class Simulation(unittest.TestCase):
    def test_external_prior_precedence(self):
        cue = Experience(10, "cue", -0.1, 0.2, danger=0.5, external_prior=Expectation(9, 10))
        plain = replace(cue, external_prior=None)
        actor = Character("a", learning=True)
        decision = actor.respond(cue)
        self.assertEqual(actor.replay(actor.memory, decisions=True), [decision])
        self.assertEqual(
            decision, Character("a", learning=True).respond(plain, expectation=cue.external_prior)
        )
        self.assertNotEqual(decision, Character("a", learning=True).respond(plain))
        for method in (Character.respond, Character.observe):
            self.assertEqual(method(Character("a"), plain), method(Character("a"), cue))
        self.assertEqual(actor.replay([cue]), [Character("a", learning=True).observe(cue)])
        override = Expectation(1, 10)
        actor = Character("a", learning=True)
        choice = actor.respond(cue, expectation=override)
        self.assertEqual(actor.latest.external_prior, override)
        self.assertEqual(actor.replay(actor.memory, decisions=True), [choice])

    def test_invalid_prior_does_not_consume_an_event(self):
        actor = Character("a", learning=True, physiology=Profile())
        actor.advance(0)
        event = Experience(10, "cue", 0, 0.2)
        signal = SocialSignal(10, "id", "peer", "a", "alarm", 0.5)
        for apply, item in ((actor.respond, event), (actor.receive, signal)):
            self.assertRaises(TypeError, apply, item, expectation=object())
        self.assertEqual(actor.physiology.time, 0)
        self.assertEqual(actor.experience_count, 0)
        self.assertIsNotNone(actor.receive(signal))

    def test_retained_evidence(self):
        x = Expectation().updated(True, 1, 1).updated(False, 0.5, 0.5)
        self.assertEqual((x.observations, x.support, x.probability), (2, 1.0, 0.5))
        self.assertAlmostEqual(x.uncertainty, 0.25)
        self.assertRaises(ValueError, x.updated, None, 0.9, 1)
        self.assertRaises(ValueError, Expectation, 1, 2, 0.5)
        model = PreferenceLearner("abc", retention=0.5)
        before = model.observe("i", "x", "a")
        self.assertEqual(before, model.predict("i", "y"))
        self.assertEqual(before, model.predict("j", "x"))
        self.assertEqual(before.majority_lower_bound("a"), 0)
        model.observe("i", "x", "a")
        model.restore("j", "x", model.state("i", "x"))
        prediction = model.predict("j", "x")
        self.assertAlmostEqual(sum(prediction.probabilities.values()), 1.0)
        self.assertEqual(prediction, model.predict("i", "x"))
        self.assertLess(prediction.majority_lower_bound("a"), 0.5)
        self.assertRaises(ValueError, model.observe, "j", "x", "unknown")
        self.assertEqual(prediction, model.predict("j", "x"))

    def test_clock_boundaries(self):
        character = Character("a", Personality(recovery_half_life_seconds=5e-324))
        initial = character.observe(Experience(-1e308, "cue", -0.1, 0.4))
        character.advance(-1e308, demand=1)
        self.assertEqual(character.emotion_at(1e308, recovery_rate=0), initial)
        character.context("first", 4, 1)
        self.assertRaises(ValueError, character.context, "other", 3, 0)
        model = PreferenceLearner("ab")
        n = 2**53 - 1
        model.restore("a", "x", {"observations": n, "weights": {"a": n, "b": 0}})
        self.assertRaises(ValueError, model.observe, "a", "x", "b")

    def test_dwell_and_interruption(self):
        a, b = Character("a"), Character("b", physiology=Profile())
        for index in range(61):
            if not index % 3:
                coarse = a.context("x", index, 0.4)
            fine = b.context("x", index, 0.4)
        self.assertAlmostEqual(coarse[0], fine[0], places=12)
        a.context("other", 61, 0.2)
        self.assertLess(a.context("x", 62, 0.4)[0], coarse[0])
        e = Experience(62, "cue", -0.2, 0.3)
        self.assertEqual(a.observe(e), b.observe(e))
        b.measure(Measurement(63, "rest", 0.8, True))
        b.advance(63, exertion=0.5)
        self.assertIsNone(b.measure(Measurement(123, "rest", 0.2, True, followup=True)))
        self.assertFalse(b.learn("cue", True).observations)

    def test_social_replay(self):
        agent = Character("a", learning=True)
        prior = agent.learn("alarm", True, witnessed=True)
        decision = agent.receive(SocialSignal(1, "e", "b", "a", "alarm", 0.8), expectation=prior)
        self.assertEqual(agent.replay(agent.memory, decisions=True), [decision])

    def test_physiological_time(self):
        for profile in (Profile(), Profile(recovery=90)):
            a, b = Physiology(profile), Physiology(profile)
            a.advance(0)
            b.advance(0)
            for end, demand in ((40, 0.9), (85, 0), (150, 0.9), (300, 0)):
                a.advance(end, demand, 0.2)
                while b.time < end:
                    b.advance(min(b.time + 3.7, end), demand, 0.2)
                for key, value in a.snapshot().items():
                    self.assertTrue(0 <= value <= 1)
                    self.assertAlmostEqual(value, b.snapshot()[key], places=11)
            self.assertGreater(a.strain, a.acute)
            a.advance(5000)
            self.assertAlmostEqual(a.activation, profile.resting)
            a.advance(0)
            self.assertEqual(a.strain, 0)
            self.assertRaises(ValueError, a.advance, 1, float("nan"))
        c = Character("x", physiology=Profile())
        c.advance(0)
        c.advance(90, exertion=0.8)
        self.assertGreater(c.physiology.activation, 0.5)
        self.assertEqual(c.emotion_at(90), Character("control").emotion_at(90))

    def test_appraisal_and_independent_evidence(self):
        events = [
            Experience(0, "load", -0.1, 0.3, danger=0.8),
            Experience(30, "load", -0.1, 0.3, danger=0.4),
            SocialSignal(40, "1", "friend", "x", "reassurance", 0.8),
        ]
        agents = [
            Character("x", Personality(agency=a), learning=True, physiology=Profile())
            for a in (0.1, 0.9)
        ]
        for c in agents:
            decisions = [c.respond(e) for e in events[:2]]
            before = c.physiology.acute
            decisions.append(c.receive(events[2]))
            self.assertLess(c.physiology.acute, before)
            self.assertEqual(c.replay(events, decisions=True), decisions)
        self.assertEqual(agents[0].physiology.activation, agents[1].physiology.activation)
        self.assertGreater(agents[0].emotion_at(40).fear, agents[1].emotion_at(40).fear)
        c = agents[0]
        label = "physiology/recovery/load"
        self.assertIsNone(c.measure(Measurement(45, "load", 0.7)))
        c.measure(Measurement(50, "load", 0.8, True))
        c.measure(Measurement(110, "load", 0.6, True, True, True))
        self.assertEqual(c.expectation(label).observations, 0)
        c.measure(Measurement(200, "load", 0.7, True))
        sample = Measurement(260, "load", 0.6, True, followup=True)
        prior, slow, after = c.measure(sample)
        self.assertTrue(slow)
        self.assertEqual(prior.observations, 0)
        self.assertLess(after.uncertainty, prior.uncertainty)
        self.assertIsNone(c.measure(sample))
        c.measure(Measurement(320, "load", 0.8, True))
        c.measure(Measurement(380, "load", 0.1, True, followup=True))
        self.assertLess(c.expectation(label).influence, after.influence)
        self.assertEqual(agents[1].expectation(label).observations, 0)


if __name__ == "__main__":
    unittest.main()
