import json
import math
import pickle
import unittest
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal

from semblance import (
    Action,
    Character,
    Experience,
    Goal,
    Interaction,
    OutcomeLearner,
    Personality,
    Profile,
)


class BehavioralAdaptation(unittest.TestCase):
    def test_weighted_danger_after_one_half_life(self):
        for adverse, expected in ((True, 0.2734375), (False, 0.244140625)):
            c = Character("a", adaptation=True, memory_limit=1)
            c.respond(Experience(0, "cue", 0, 0, adverse, weight=0.5, adaptation_id=1))
            restored = Character.restore(c.save())
            self.assertEqual(restored.adaptation_at("cue", 3600, 0.25).effective, expected)

    def test_causal_control_reversal_and_recovery(self):
        guard = Character("g", adaptation=True, memory_limit=1)
        baseline = Character("g", memory_limit=1)
        original = guard.personality
        probe = Experience(0, "bell", 0, 0, danger=0.5)
        self.assertEqual(guard.adaptation_at("bell", 0).contribution, 0)
        for i in range(1, 17):
            guard.observe(replace(probe, adaptation_id=i, adverse_outcome=False))
            baseline.observe(probe)
            self.assertEqual(guard.adaptation_at("bell", 0).tendency, 0.75**i - 1)
        quiet = guard.adaptation_at("bell", 0)
        self.assertGreater(quiet.effective, 0)
        self.assertEqual(guard.adaptation_at("bell", 0, 1).effective, 1)
        self.assertEqual(guard.adaptation_at("port", 0).effective, 0.5)
        # Suppress ordinary recall to isolate adaptation
        decision = guard.respond(
            replace(probe, adaptation_id=17, adverse_outcome=True), recall=False
        )
        self.assertEqual(decision.appraisal.danger, quiet.effective)
        plain = baseline.respond(probe, recall=False)
        for field in ("self_preservation", "avoidance", "hesitation"):
            self.assertLess(getattr(decision, field), getattr(plain, field))
        for i in range(18, 34):
            guard.observe(replace(probe, adaptation_id=i, adverse_outcome=True))
        wary = guard.adaptation_at("bell", 0)
        self.assertGreater(wary.effective, plain.appraisal.danger)
        self.assertGreater(
            guard.respond(probe, recall=False).self_preservation, plain.self_preservation
        )
        guard.observe(replace(probe, adaptation_id=34, adverse_outcome=False))
        corrected = guard.adaptation_at("bell", 0)
        self.assertTrue(0 < corrected.tendency < wary.tendency)
        future = guard.adaptation_at("bell", 3600)
        self.assertEqual(future.tendency, corrected.tendency / 2)
        self.assertEqual(future.observations, corrected.observations)
        for i in range(3601):
            guard.advance(i)
        self.assertEqual(guard.adaptation_at("bell", 3600), future)
        self.assertEqual(guard.adaptation_at("bell", 1e300).contribution, 0)
        self.assertIs(guard.personality, original)
        self.assertRaises(AttributeError, setattr, future, "effective", 1)

    def test_channels_and_disable(self):
        for learning in (False, True):
            g = Character("g", learning=learning, adaptation=True, physiology=Profile())
            other = Character("g", learning=learning, physiology=Profile())
            untagged = Experience(0, "bell", -1, 1, True, danger=1)
            self.assertEqual(g.respond(untagged), other.respond(untagged))
            self.assertEqual(g.adaptation_at("bell", 0).observations, 0)
            e = Experience(1, "warning", 0, 0, True, adaptation_id=1)
            before = g.respond(e)
            self.assertEqual(before.appraisal.danger, 0)
            self.assertEqual(g.expectation("warning").observations, 0)
            after = g.respond(Experience(2, "warning", 0, 0))
            self.assertEqual(after.appraisal.outcome_support, 0)
            self.assertGreater(after.appraisal.danger, 0)
            g.set_goal(Goal("watch"))
            g.interact(Interaction(2, "thanks", "Ada", benefit=1))
            model = OutcomeLearner(["x", "y"])
            actions = [
                Action("x", self_preservation=1, goals={"watch": 1}, affinity=1),
                Action("y", available=False),
            ]
            saved = pickle.dumps((g, model))
            for _ in range(3):
                result = g.evaluate_actions(
                    after,
                    actions,
                    other_id="Ada",
                    learner=model,
                    influence=0.5 if learning else 0,
                    explain=True,
                )
                self.assertEqual((result.best, result.excluded), ("x", ("y",)))
                self.assertGreater(result.scores[0].social_utility, 0)
                self.assertEqual(result.scores[0].goal_utility, 1)
                g.adaptation_at("missing", 400)
            self.assertEqual(pickle.dumps((g, model)), saved)
            g.set_adaptation(False)
            off = g.adaptation_at("warning", 2)
            self.assertEqual(off.contribution, 0)
            self.assertGreater(off.tendency, 0)
            g.set_adaptation(True)
            self.assertEqual(g.adaptation_at("warning", 2).tendency, off.tendency)
            g.reset_adaptation()
            self.assertEqual(g.adaptation_at("warning", 2).observations, 0)
            self.assertEqual(g.goals[0].name, "watch")
            self.assertEqual(g.relationship("Ada").direct.count, 1)
            self.assertEqual(g.experience_count, 3)

    def test_feedback_and_atomic_retries(self):
        g = Character("g", learning=True, adaptation=True, physiology=Profile(), memory_limit=2)
        e = Experience(2, "alarm", 0, 0.8, danger=1, weight=0.5, adaptation_id=1)
        g.respond(e)
        self.assertEqual(g.adaptation_at("alarm", 3).observations, 0)
        token = g.save_adaptation()
        frozen = pickle.dumps(g)
        for bad in (None, 0, 1.0, True, -1, 2**53, math.nan, math.inf, Decimal(1)):
            if bad != 0:
                self.assertRaises(ValueError, replace, e, adaptation_id=bad)
            self.assertRaises(ValueError, g.resolve_adaptation, bad, 3, True)
            if bad is not None and bad != 2**53:
                self.assertRaises(ValueError, g.resolve_adaptation, 1, bad, False)
        for bad in (None, 0, 1, "harm", math.inf):
            self.assertRaises(ValueError, g.resolve_adaptation, 1, 3, bad)
        for bad in (
            e,
            replace(e, label="other"),
            replace(e, adaptation_id=2, time_seconds=1),
            replace(e, adaptation_id=2, label=" "),
            replace(e, adaptation_id=2, consequence=0),
        ):
            self.assertRaises(ValueError, g.respond, bad)
        self.assertEqual(pickle.dumps(g), frozen)
        other = Character("other")
        other.restore_adaptation(token)
        for a in (g, other):
            a.resolve_adaptation(1, 3, True)
            self.assertEqual(a.adaptation_at("alarm", 3).tendency, 0.125)
            self.assertRaises(ValueError, a.resolve_adaptation, 1, 3, False)
            self.assertRaises(ValueError, a.respond, replace(e, adaptation_id=2))
            a.respond(replace(e, time_seconds=3, adaptation_id=2))
            a.resolve_adaptation(2, 4, False)
        self.assertEqual(g.save_adaptation(), other.save_adaptation())

    def test_outcome_timing_does_not_change_recall(self):
        for learning in (False, True):
            for adverse in (False, True):
                inline, pending = [
                    Character("guard", learning=learning, adaptation=True) for _ in range(2)
                ]
                cue = Experience(0, "bell", -1, 0.1, danger=0.25, adaptation_id=1)
                self.assertEqual(
                    inline.respond(replace(cue, adverse_outcome=adverse)), pending.respond(cue)
                )
                pending.resolve_adaptation(1, 0, adverse)
                probe = Experience(1, "bell", 0, 0, danger=0.25)
                d = inline.respond(probe)
                self.assertGreater(d.appraisal.remembered_adversity, 0)
                self.assertEqual(d, pending.respond(probe))
                self.assertEqual(inline.save_adaptation(), pending.save_adaptation())

    def test_missing_feedback_does_not_restart_recovery(self):
        g = Character("g", memory_limit=1, adaptation=True)
        g.observe(Experience(0, "A", 0, 0, True, adaptation_id=1))
        expected = g.adaptation_at("A", 3600)
        for i in range(1, 25001):
            g.observe(Experience(i * 1e-10, "A", 0, 0, adaptation_id=i + 1))
        g.observe(Experience(1800, "A", 0, 0, adaptation_id=25002))
        saved = g.save_adaptation()
        restored = Character("g")
        restored.restore_adaptation(saved)
        for actor in (g, restored):
            self.assertEqual(actor.adaptation_at("A", 3600), replace(expected, pending_id=25002))
            actor.resolve_adaptation(25002, 3600, False)
            self.assertEqual(actor.adaptation_at("A", 3600).tendency, -0.15625)
            actor.set_adaptation(False)
            before = pickle.dumps(actor)
            self.assertRaises(ValueError, actor.respond, Experience(3599, "A", 0, 0))
            self.assertEqual(before, pickle.dumps(actor))
            actor.respond(Experience(3600, "A", 0, 0))

    def test_impossible_feedback_order_and_clocks(self):
        g = Character("g", adaptation=True)
        g.observe(Experience(1, "bell", 0, 0, adaptation_id=1))
        saved = g.save_adaptation()
        bad = json.loads(saved)
        bad[3] = 2
        self.assertRaises(ValueError, g.restore_adaptation, json.dumps(bad))
        bad = json.loads(saved)
        bad[2] = 2
        bad[4].insert(0, ["other", [2, 1, 0.25, 1, 0]])
        self.assertRaises(ValueError, g.restore_adaptation, json.dumps(bad))
        bad = json.loads(saved)
        bad[4][0][1][-1] = 2
        self.assertRaises(ValueError, g.restore_adaptation, json.dumps(bad))
        self.assertEqual(g.save_adaptation(), saved)

    def test_limits_reset_and_invalid_snapshots(self):
        g = Character("guard", adaptation=True, memory_limit=1)
        for i in range(1, 33):
            g.observe(Experience(i, str(i), 0, 0, adaptation_id=i))
        g.adaptation_at("1", 33)
        self.assertRaises(ValueError, g.observe, Experience(33, "1", 0, 0, adaptation_id=32))
        g.observe(Experience(33, "33", 0, 0, True, adaptation_id=33))
        self.assertRaises(ValueError, g.resolve_adaptation, 1, 34, True)
        g.resolve_adaptation(2, 34, False)
        g.reset_adaptation("2")
        self.assertEqual(g.adaptation_at("2", 34).observations, 0)
        self.assertEqual(g.adaptation_at("33", 34).observations, 1)
        g.observe(Experience(35, "1", 0, 0, adaptation_id=34))
        g.observe(Experience(36, "1", 0, 0, adaptation_id=35))
        self.assertRaises(ValueError, g.resolve_adaptation, 34, 36, True)
        saved = g.save_adaptation()
        for index, value in [
            (0, 0),
            (0, True),
            (1, 40),
            (1, math.nan),
            (2, 0.5),
            (2, math.inf),
            (3, -1),
            (3, 36),
            (4, -1),
            (4, False),
            (4, 0),
        ]:
            bad = json.loads(saved)
            bad[4][-1][1][index] = value
            self.assertRaises(ValueError, g.restore_adaptation, json.dumps(bad))
        for index, value in [
            (0, "SA00"),
            (1, 1),
            (2, 2**53),
            (3, math.inf),
            (4, {}),
            (4, [[]]),
            (4, json.loads(saved)[4] * 2),
        ]:
            bad = json.loads(saved)
            bad[index] = value
            self.assertRaises(ValueError, g.restore_adaptation, json.dumps(bad))
        self.assertEqual(g.save_adaptation(), saved)
        g.observe(Experience(37, "1", 0, 0, adaptation_id=2**53 - 1))
        g.resolve_adaptation(2**53 - 1, 37, False)
        g.reset_adaptation()
        self.assertRaises(ValueError, g.observe, Experience(38, "1", 0, 0, adaptation_id=1))

    def test_replay_and_restored_decisions(self):
        guard = Character("g", adaptation=True, memory_limit=2)
        events = [
            Experience(i, "bell", 0, 0.1, i > 5, danger=0.5, adaptation_id=i + 1) for i in range(12)
        ]
        live = [guard.respond(e) for e in events]
        self.assertEqual(live, guard.replay(events, decisions=True))
        saved = guard.save_adaptation()
        resumed = deepcopy(guard)
        resumed.reset_adaptation()
        resumed.restore_adaptation(saved)
        options = [Action("cover", self_preservation=1), Action("wait", bias=0.4)]
        for i in range(12, 22):
            e = Experience(100 * i, "bell", 0, 0, danger=0.5, adaptation_id=i + 1)
            a, b = guard.respond(e), resumed.respond(e)
            self.assertEqual(a, b)
            self.assertEqual(
                guard.evaluate_actions(a, options), resumed.evaluate_actions(b, options)
            )
            for actor in guard, resumed:
                actor.resolve_adaptation(i + 1, 100 * i + 10, False)
            self.assertEqual(guard.save_adaptation(), resumed.save_adaptation())

    def test_pending_order_and_reachable_counts(self):
        g = Character("guard", adaptation=True)
        for i in (1, 2, 10):
            g.observe(Experience(0, str(i), 0, 0, adaptation_id=i))
        saved = g.save_adaptation()
        bad = json.loads(saved)
        bad[-1][:2] = reversed(bad[-1][:2])
        self.assertRaises(ValueError, g.restore_adaptation, json.dumps(bad))
        bad = json.loads(saved)
        bad[-1][1][1][3] = 1
        self.assertRaises(ValueError, g.restore_adaptation, json.dumps(bad))
        self.assertEqual(g.save_adaptation(), saved)
        for i in (2, 1, 10):
            g.resolve_adaptation(i, 1, True)
            g.restore_adaptation(g.save_adaptation())
            self.assertEqual(g.adaptation_at(str(i), 1).observations, 1)

    def test_saturation_and_individuality(self):
        actors = [
            Character("g", Personality(caution=c), adaptation=True, memory_limit=1)
            for c in (0.1, 0.9)
        ]
        history = [
            Experience(i, "cue", 0, 0, i < 1000 or i % 2 == 0, adaptation_id=i + 1)
            for i in range(3000)
        ]
        for a in actors:
            for e in history[:1000]:
                a.observe(e)
            self.assertGreater(a.adaptation_at("cue", 1000).tendency, 0.99)
            for e in history[1000:]:
                a.observe(e)
            self.assertLess(a.adaptation_at("cue", 3000).tendency, 0)
            self.assertEqual(a.replay(history), [a.emotion_at(3000)] * len(history))
        self.assertEqual(actors[0].save_adaptation(), actors[1].save_adaptation())
        values = [
            a.respond(Experience(3000, "cue", 0, 0, danger=0.5)).self_preservation for a in actors
        ]
        self.assertLess(*values)


if __name__ == "__main__":
    unittest.main()
