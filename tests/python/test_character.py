import json
import math
import unittest
from dataclasses import asdict, replace

from semblance import (
    Action,
    Character,
    Expectation,
    Experience,
    Goal,
    Interaction,
    Measurement,
    OutcomeLearner,
    Personality,
    Physiology,
    PreferenceLearner,
    Profile,
    SocialSignal,
)


class Runtime(unittest.TestCase):
    def test_followup_belongs_to_the_character_that_took_the_sample(self):
        owner = Character("a", physiology=Profile(), learning=True)
        other = Character("b", physiology=Profile(), learning=True)
        owner.measure(Measurement(0, "rest", 0.8, True))
        followup = Measurement(60, "rest", 0.2, True, followup=True)
        before = owner.save(), other.save()
        with self.assertRaisesRegex(ValueError, "owns this physiology"):
            owner.physiology.measure(followup, other)
        self.assertEqual((owner.save(), other.save()), before)
        prior, slow, posterior = owner.measure(followup)
        self.assertFalse(slow)
        self.assertLess(posterior.probability, prior.probability)
        self.assertEqual(other.save(), before[1])

    def test_large_exact_integers_follow_binary64_arithmetic(self):
        effect = 2**800
        actor = Character("a", Personality(effect, effect), learning=True, physiology=Profile())
        start = -(2**1023)
        state = actor.observe(Experience(start, "cue", -effect, effect, True))
        self.assertEqual((state.valence, state.arousal), (-1, 1))
        self.assertGreater(actor.expectation("cue").probability, 0.5)
        actor.context("room", start, 1)
        actor.advance(-start, demand=1)
        self.assertEqual(actor.context("room", -start, 0), (0, 0))
        self.assertEqual(actor.physiology.time, -start)
        self.assertEqual(Character.restore(actor.save()).save(), actor.save())

    def test_portable_character_inputs(self):
        self.assertRaises(ValueError, Character, "a", memory_limit=2**63)
        self.assertRaises(ValueError, Experience, 0, "\ud800", 0, 0)
        self.assertRaises(ValueError, Measurement, 0, "\ud800", 0)
        for body in (None, Profile()):
            c = Character("a", physiology=body, learning=True)
            c.advance(0)
            before = c.save()
            self.assertRaises(ValueError, c.advance, 1, exertion=True)
            self.assertRaises(ValueError, c.advance, 1, physiological_demand=math.nan)
            self.assertRaises(ValueError, c.advance, 10**400)
            self.assertRaises(ValueError, c.context, "\ud800", 1, 0)
            self.assertRaises(ValueError, c.learn, "\ud800", True)
            self.assertRaises(ValueError, c.expectation, "cue", witnessed=1)
            self.assertRaises(ValueError, c.respond, Experience(1, "cue", 0, 0), recall=1)
            if body:
                self.assertRaises(ValueError, c.physiology.cue, False, 0.5)
            self.assertEqual(c.save(), before)

    def test_inspect_explain_and_record_executed_choice(self):
        guard = Character("guard", learning=True, adaptation=True, physiology=Profile())
        guard.set_goal(Goal("protect"))
        guard.interact(Interaction(0, "promise", "Ada", reliability=1))
        guard.observe(Experience(0, "bell", 0, 0, True, danger=0.5, adaptation_id=1))
        cue = guard.adaptation_at("bell", 1)
        decision = guard.respond(Experience(1, "bell", 0, 0, danger=0.5, adaptation_id=2))
        model = OutcomeLearner(["stay", "inspect"])
        actions = [
            Action("stay", bias=-1, trust=0.7),
            Action("inspect", self_preservation=0.5, goals={"protect": 1}),
            Action("locked", available=False),
        ]
        before = guard.save(), model.save()
        for _ in range(3):
            state = guard.inspect()
            self.assertEqual(state.emotion, decision.emotion)
            self.assertEqual(state.physiology.activation, guard.physiology.activation)
            self.assertEqual(state.adaptations[0].pending_id, 2)
            appraisal = decision.appraisal
            self.assertEqual(
                cue.effective * (1 + 0.4 * (guard.personality.caution - appraisal.control)),
                appraisal.danger,
            )
            self.assertRaises(AttributeError, setattr, state.physiology, "acute", 0)
            self.assertRaises(AttributeError, setattr, state.relationships[0], "other_id", "Eli")
            result = guard.evaluate_actions(
                decision, actions, learner=model, influence=0.25, explain=True, other_id="Ada"
            )
            report = json.loads(json.dumps(result.as_dict(), allow_nan=False))
            self.assertEqual(report["ranked"], ["inspect", "stay"])
            self.assertEqual(report["excluded"], ["locked"])
            self.assertEqual(report["scores"][1]["goals"][0]["name"], "protect")
            for row in report["scores"]:
                self.assertEqual(
                    row["score"],
                    row["behavioral"]
                    + row["learned"]
                    + row["goal_utility"]
                    + row["social_utility"],
                )
                self.assertEqual(row["learned"], row["probability"] * 0.25)
            json.dumps(asdict(state), allow_nan=False)
        self.assertEqual(before, (guard.save(), model.save()))
        token = model.record("stay", context="gate")
        guard, model = Character.restore(guard.save()), OutcomeLearner.restore(model.save())
        self.assertEqual(model.pending_feedback(), ((token, "gate", "stay"),))
        self.assertEqual(model.predict("gate").previous, "stay")
        self.assertIsNone(model.predict("gate").feedback)
        before = guard.save(), model.save()
        self.assertRaises(ValueError, model.resolve, token, math.inf)
        self.assertRaises(ValueError, guard.resolve_adaptation, 2, 0, False)
        self.assertEqual(before, (guard.save(), model.save()))
        model.resolve(token, -1)
        guard.resolve_adaptation(2, 5, False)
        self.assertEqual(model.predict("gate").feedback, -1)
        self.assertEqual(model.pending_feedback(), ())
        self.assertRaisesRegex(ValueError, "token", model.resolve, token, 0)
        self.assertRaises(ValueError, guard.resolve_adaptation, 2, 5, False)


class Simulation(unittest.TestCase):
    def test_first_response_to_danger(self):
        decision = Character("a").respond(Experience(0, "cue", -0.2, 0.1, danger=0.5))
        self.assertAlmostEqual(decision.appraisal.control, 0.5)
        self.assertAlmostEqual(decision.appraisal.uncertainty, 0.75)
        self.assertAlmostEqual(decision.appraisal.danger, 0.5)
        self.assertAlmostEqual(decision.emotion.valence, -0.26)
        self.assertAlmostEqual(decision.emotion.arousal, 0.13)
        self.assertAlmostEqual(decision.emotion.fear, 0.092)
        self.assertAlmostEqual(decision.self_preservation, 0.3776)

    def test_impulses_pressure_and_recovery(self):
        actor = Character("a")
        actor.advance(0)
        self.assertEqual(actor.observe(Experience(0, "shock", 0, 0.5)).arousal, 0.5)
        self.assertEqual(actor.observe(Experience(0, "shock", 0, 0.5)).arousal, 0.75)
        self.assertEqual(actor.observe(Experience(0, "calm", 0, -0.25)).arousal, 0.5)
        self.assertEqual(actor.emotion_at(60).arousal, 0.25)
        self.assertAlmostEqual(actor.observe(Experience(60, "shock", 0, 0.2)).arousal, 0.4)

        def simulate(hz, sensitivity):
            person = Character("a", Personality(arousal_sensitivity=sensitivity))
            person.advance(0)
            person.respond(Experience(0, "onset", 0, 0.12))
            for i in range(1, 30 * hz + 1):
                person.advance(i / hz, demand=0.6)
            self.assertEqual(person.experience_count, 1)
            state = person.emotion_at(30)
            self.assertAlmostEqual(person.emotion_at(90).arousal, state.arousal / 2)
            return state

        coarse, fine = simulate(1, 1), simulate(60, 1)
        for name in vars(coarse):
            self.assertAlmostEqual(getattr(fine, name), getattr(coarse, name), places=12)
        self.assertLess(simulate(4, 0.4).arousal, coarse.arousal)
        self.assertLess(coarse.arousal, simulate(4, 1.6).arousal)
        self.assertEqual(simulate(4, 0).arousal, 0)
        intense = Character("a", Personality(arousal_sensitivity=1e308))
        for _ in range(2):
            self.assertEqual(intense.observe(Experience(0, "shock", 0, 10)).arousal, 1)

    def test_same_present_different_history(self):
        def trade(outcomes, *, recall=True, recall_outcomes=True):
            actor = Character("guard", memory_limit=4, recall_outcomes=recall_outcomes)
            cue = Experience(30, "trade", 0, 0.12, danger=0.45, location="port", other_id="trader")
            for i, value in enumerate(outcomes):
                # Zero deltas isolate recall from residual emotion
                actor.observe(
                    replace(cue, time_seconds=10 * i, arousal_delta=0, danger=0, consequence=value)
                )
            return actor.respond(cue, recall=recall)

        histories = [[v] * 3 for v in (-1, 0, 1)]
        for control in ({"recall": False}, {"recall_outcomes": False}):
            decisions = [trade(values, **control) for values in histories]
            self.assertEqual(decisions, [decisions[0]] * 3)

        harm, neutral, benefit = [trade(values) for values in histories]
        self.assertEqual(harm, trade(histories[0]))
        self.assertEqual(harm.appraisal.familiarity, benefit.appraisal.familiarity)
        self.assertGreater(harm.appraisal.danger, neutral.appraisal.danger)
        self.assertLess(benefit.appraisal.danger, neutral.appraisal.danger)
        self.assertGreater(benefit.appraisal.control, neutral.appraisal.control)
        self.assertLess(neutral.appraisal.uncertainty, trade([]).appraisal.uncertainty)
        for name in ("avoidance", "hesitation"):
            self.assertGreater(getattr(harm, name), getattr(neutral, name))
            self.assertGreater(getattr(neutral, name), getattr(benefit, name))
        for name in ("initiative", "cooperation"):
            self.assertLess(getattr(harm, name), getattr(neutral, name))
            self.assertLess(getattr(neutral, name), getattr(benefit, name))

    def test_pressure_replay_across_update_rates(self):
        def pressure(hz):
            actor = Character("guard", memory_limit=4)
            actor.advance(0)
            levels = {}
            for tick in range(1, 180 * hz + 1):
                t = tick / hz
                actor.advance(t, demand=0.6 if t <= 60 else 0)
                if t in (15, 45):
                    actor.respond(Experience(t, "alert", 0, 0.12))
                if t in (15, 45, 60, 120, 180):
                    levels[t] = actor.emotion_at(t).arousal
            self.assertEqual(actor.experience_count, 2)
            return levels

        reference = pressure(1)
        for hz in (4, 60):
            for t, a in pressure(hz).items():
                self.assertAlmostEqual(a, reference[t], places=12)
        self.assertEqual(reference, pressure(1))
        self.assertAlmostEqual(reference[60] / 4, reference[180])

    def test_threat_anticipation_and_safe_familiarity(self):
        def encounter(history, *, place="gate", delay=0, recall=True, outcomes=True):
            actor = Character("scout", recall_outcomes=outcomes)
            for i, value in enumerate(history):
                actor.observe(Experience(i, "attack", 0, 0, location="gate", consequence=value))
            cue = Experience(10 + delay, "attack", -0.06, 0.12, danger=0.5, location=place)
            return actor.respond(cue, recall=recall)

        fresh = encounter([])
        harmful = encounter([-0.5])
        self.assertGreater(harmful.emotion.arousal, fresh.emotion.arousal)
        self.assertGreater(harmful.avoidance, fresh.avoidance)
        self.assertGreater(encounter([-1]).emotion.arousal, harmful.emotion.arousal)
        self.assertGreater(encounter([-0.5] * 3).emotion.arousal, harmful.emotion.arousal)
        self.assertLess(encounter([0] * 3).emotion.arousal, encounter([0]).emotion.arousal)
        self.assertLess(encounter([0] * 3).hesitation, fresh.hesitation)
        self.assertLess(encounter([0]).emotion.arousal, fresh.emotion.arousal)
        self.assertEqual(encounter([-1], place="court"), fresh)
        self.assertEqual(encounter([-1], recall=False), fresh)
        self.assertEqual(encounter([-1], outcomes=False), encounter([0], outcomes=False))
        self.assertEqual(encounter([-1], outcomes=False).emotion, encounter([0]).emotion)
        self.assertGreater(encounter([-1, 1, 1]).appraisal.expected_consequence, 0)
        self.assertAlmostEqual(encounter([-1], delay=12000).emotion.arousal, fresh.emotion.arousal)

    def test_harm_offset_only_applies_to_positive_impulses(self):
        actor = Character("scout")
        actor.observe(Experience(0, "cue", 0, 0.6, consequence=-1))
        response = actor.respond(Experience(0, "cue", 0.1, -0.1, consequence=1))
        a = response.appraisal
        self.assertEqual(a.expected_consequence, -0.5)
        self.assertGreater(a.gain(arousal=True), a.gain())
        self.assertAlmostEqual(response.emotion.arousal, 0.6 - 0.1 * a.gain())
        self.assertAlmostEqual(response.emotion.valence, 0.1 * a.gain())
        self.assertEqual(
            actor.respond(Experience(0, "cue", 0, 0)).appraisal.expected_consequence, 0
        )

    def test_completed_consequences_are_causal_and_contextual(self):
        cue = Experience(1, "trade", 0, 0.12, location="port", other_id="A")
        for learning in (False, True):
            for consequence in (-1, 0, 1):
                actor = Character("a", learning=learning)
                completed = replace(cue, consequence=consequence)
                first = actor.respond(completed)
                self.assertEqual(first, Character("fresh").respond(cue))
                self.assertEqual(actor.expectation("trade").observations, 0)
                for change in (dict(location="pass"), dict(other_id="B"), dict(label="aid")):
                    seen = actor.respond(replace(cue, **change)).appraisal
                    self.assertEqual(seen, first.appraisal)
                again = actor.respond(cue)
                self.assertEqual(again.appraisal.remembered_adversity, -consequence / 2)
                self.assertEqual(again.appraisal.outcome_support, 0.5)
                self.assertEqual(actor.replay(actor.memory, decisions=True)[-1], again)
        for bad in (True, "hit", float("nan"), 1.1, -1.1):
            self.assertRaises(ValueError, replace, cue, consequence=bad)
        self.assertRaises(ValueError, replace, cue, location=None)
        self.assertRaises(ValueError, replace, cue, other_id=2)
        self.assertRaises(ValueError, replace, cue, consequence=-1, adverse_outcome=True)

    def test_feelings_are_not_evidence_of_an_outcome(self):
        actor = Character("a")
        cue = Experience(0, "crossing", -0.6, 0)
        actor.observe(cue)
        seen = actor.respond(replace(cue, valence_delta=0)).appraisal
        self.assertGreater(seen.remembered_adversity, 0)
        self.assertEqual(seen.outcome_support, 0)
        self.assertEqual(seen.expected_consequence, 0)
        self.assertEqual(seen.gain(arousal=True), seen.gain())
        self.assertEqual(seen.control, 0.5)
        # A confirmed neutral outcome counts as evidence even for a frightening cue
        actor = Character("a")
        actor.observe(replace(cue, consequence=0))
        again = actor.respond(cue).appraisal
        self.assertEqual(again.remembered_adversity, 0)
        self.assertEqual(again.outcome_support, 0.5)

    def test_binary_learning_has_one_evidence_channel(self):
        for adverse in (False, True):
            event = Experience(1, "cue", -0.5, 0.1, adverse)
            probe = Experience(2, "cue", 0, 0.1, danger=0.4)
            learner = Character("a", learning=True)
            self.assertEqual(learner.respond(event), Character("a").respond(event))
            self.assertEqual(learner.expectation("cue").observations, 1)
            self.assertEqual(learner.respond(probe).appraisal.outcome_support, 0)
            actor = Character("a")
            actor.observe(event)
            memory = actor.respond(probe).appraisal
            self.assertGreater(memory.outcome_support, 0)
            self.assertEqual(memory.remembered_adversity, memory.outcome_support * adverse)

    def test_reversal_recency_and_salience(self):
        cue = Experience(0, "trade", 0, 0, danger=0.4)

        def recall(values, delay=0, weight=1):
            actor = Character("a")
            for i, value in enumerate(values):
                actor.observe(replace(cue, time_seconds=i, consequence=value, weight=weight))
            return actor.respond(replace(cue, time_seconds=len(values) + delay)).appraisal

        harm = recall([-1])
        self.assertGreater(recall([-1, -1]).danger, harm.danger)
        self.assertLess(recall([0, 0]).uncertainty, recall([0]).uncertainty)
        self.assertEqual(recall([None]).outcome_support, 0)
        self.assertGreater(recall([0]).outcome_support, 0)
        self.assertAlmostEqual(recall([-1, None]).danger, recall([-1], delay=1).danger)
        self.assertLess(recall([-1], 120).danger, harm.danger)
        self.assertLess(recall([-1], weight=0.25).danger, harm.danger)
        self.assertAlmostEqual(recall([-1], 12000).danger, cue.danger)
        self.assertGreater(recall([-1, -1, 1]).danger, cue.danger)
        self.assertLess(recall([-1, -1, 1, 1]).danger, cue.danger)
        self.assertLess(recall([-1, -1, 1, 1, 1]).danger, recall([-1, -1, 1, 1]).danger)

    def test_long_running_bounded_replay(self):
        actor = Character("a", memory_limit=3)
        for i in range(20000):
            actor.advance(i, demand=(i % 7) / 6)
            event = Experience(i, "cue", 0, 0.12, consequence=(-1) ** i, location=str(i % 5))
            decision = actor.respond(event)
            self.assertEqual(decision.appraisal.familiarity, 0)
            self.assertTrue(0 <= decision.emotion.arousal < 1)
        self.assertEqual(actor.experience_count, 20000)
        self.assertEqual(len(actor.memory), 3)
        self.assertAlmostEqual(actor.emotion_at(30000).arousal, 0)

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

    def test_external_prior_leaves_local_evidence_in_its_own_channel(self):
        actor = Character("a", learning=True, memory_limit=1)
        actor.learn("cue", False, weight=0.5)
        witnessed = actor.learn("cue", True, witnessed=True)
        cue = Experience(1, "cue", 0, 0, True, weight=0.25, external_prior=Expectation(9, 10))
        actor.respond(cue)
        self.assertEqual(actor.expectation("cue"), Expectation(1, 2, 1.5))
        actor = Character.restore(actor.save())
        actor.observe(replace(cue, time_seconds=2, adverse_outcome=False))
        self.assertEqual(actor.expectation("cue"), Expectation(1, 3, 2.5))
        self.assertEqual(actor.expectation("cue", witnessed=True), witnessed)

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
        model = PreferenceLearner(tuple("abc"), retention=0.5)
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
        model = PreferenceLearner(tuple("ab"))
        n = 2**53 - 1
        model.restore("a", "x", {"observations": n, "weights": {"a": n, "b": 0}})
        self.assertRaises(ValueError, model.observe, "a", "x", "b")
        model.restore("a", "x", {"observations": n, "weights": {"a": float(n), "b": 0.0}})
        p = model.predict("a", "x")
        self.assertEqual(p.probabilities["a"], (n + 1) / (n + 2))
        self.assertGreater(p.uncertainty("a"), 0)
        binary = Expectation(float(n), n, float(n))
        self.assertEqual(binary.probability, p.probabilities["a"])
        self.assertEqual(binary.uncertainty, p.uncertainty("a"))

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

    def test_social_alarm_uses_capacity_once_and_remembers_the_source(self):
        actor = Character("a")
        actor.observe(Experience(0, "start", 0, 0.5))
        alarm = SocialSignal(0, "first", "b", "a", "alarm", 1)
        first = actor.receive(alarm)
        a = first.appraisal
        expected = 0.5 + 0.5 * 0.2 * 0.5 * (1 + 0.3 * a.danger + 0.2 * a.uncertainty)
        self.assertAlmostEqual(first.emotion.arousal, expected)
        other = actor.receive(replace(alarm, event_id="second", source="c", time_seconds=10))
        familiar = actor.receive(replace(alarm, event_id="third", time_seconds=20))
        self.assertEqual(other.appraisal.familiarity, 0)
        self.assertGreater(familiar.appraisal.familiarity, 0)
        self.assertEqual(familiar.appraisal.outcome_support, 0)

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
        prior, slow, recovered = c.measure(Measurement(380, "load", 0.1, True, followup=True))
        self.assertEqual(prior, after)
        self.assertFalse(slow)
        self.assertLess(recovered.influence, after.influence)
        self.assertEqual(agents[1].expectation(label).observations, 0)


if __name__ == "__main__":
    unittest.main()
