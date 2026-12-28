import json
import math
import pickle
import unittest
from copy import copy, deepcopy
from dataclasses import asdict, fields, replace
from decimal import Decimal

from semblance import (
    Action,
    ActionScore,
    Character,
    Expectation,
    Experience,
    Goal,
    GoalContribution,
    Interaction,
    Measurement,
    OutcomeLearner,
    Personality,
    Physiology,
    PreferenceLearner,
    Profile,
    SocialSignal,
)


class BehavioralAdaptation(unittest.TestCase):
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
        # Identical inputs and neutral emotions, with ordinary recall suppressed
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


class Relationships(unittest.TestCase):
    def setUp(self):
        self.guard = Character("g", learning=True, physiology=Profile(), relationship_limit=2)

    def test_independent_opinions_and_recovery(self):
        guard = self.guard
        unknown = guard.relationship("a")
        self.assertIsNone(unknown.last_time)
        self.assertEqual(
            (unknown.trust, unknown.affinity, unknown.threat, unknown.familiarity), (0, 0, 0, 0)
        )
        for t in range(3):
            guard.interact(Interaction(t, str(t), "a", reliability=1, benefit=-1, harm=1))
        r = guard.relationship("a")
        self.assertEqual((r.trust, r.affinity, r.threat, r.familiarity), (0.6, -0.6, 0.6, 0.6))
        self.assertEqual(Character("a").relationship("g").trust, 0)
        guard.interact(Interaction(3, "betrayal", "a", reliability=0))
        guard.interact(Interaction(4, "ally", "b", benefit=1, reliability=0, harm=0))
        guard.advance(10000)
        now = guard.relationship("a")
        self.assertEqual(
            (now.trust, now.affinity, now.threat, now.last_time), (1 / 3, -0.6, 0.6, 3)
        )
        ally = guard.relationship("b")
        self.assertEqual((ally.trust, ally.affinity, ally.threat), (-1 / 3, 1 / 3, -1 / 3))
        for t in range(4):
            guard.interact(Interaction(10000 + t, f"repair{t}", "a", reliability=1))
        self.assertEqual(guard.relationship("a").trust, 0.6)
        self.assertEqual(guard.relationship("a").direct.count, 8)
        self.assertEqual(guard.experience_count, 0)

    def test_missing_neutral_and_witnessed_evidence(self):
        g = self.guard
        g.interact(Interaction(0, "met", "a"))
        g.interact(Interaction(1, "neutral", "a", benefit=0))
        event = Interaction(2, "aid", "a", recipient_id="b", weight=0.5, benefit=1, harm=0)
        self.assertTrue(g.interact(event))
        self.assertFalse(g.interact(replace(event, recipient_id=None)))
        r = g.relationship("a")
        self.assertEqual(
            (r.direct.count, r.witnessed.count, r.last_witnessed_recipient), (2, 1, "b")
        )
        self.assertEqual(
            (r.direct.reliability_weight, r.direct.harm_weight, r.direct.benefit_weight), (0, 0, 1)
        )
        self.assertEqual(
            (r.trust, r.affinity, r.threat, r.familiarity), (0, 0.5 / 3.5, -0.2, 2.5 / 4.5)
        )
        self.assertEqual(g.relationship("b").familiarity, 0)
        self.assertEqual(g.memory, ())

    def test_cues_and_replay(self):
        cue = SocialSignal(2, "alarm", "a", "g", "alarm", 0.8)
        opted = replace(cue, use_trust=True)
        good = Interaction(1, "check", "a", reliability=1)
        bad = replace(good, reliability=0)

        def respond(events):
            return self.guard.replay(events, decisions=True)[0]

        neutral = respond([cue])
        self.assertEqual(respond([opted]), neutral)
        self.assertEqual(respond([bad, cue]), neutral)
        self.assertGreater(respond([good, opted]).emotion.arousal, neutral.emotion.arousal)
        self.assertLess(respond([bad, opted]).emotion.arousal, neutral.emotion.arousal)
        g = self.guard
        g.interact(good)
        before = g.save_relationships()
        self.assertRaises(ValueError, g.receive, replace(opted, time_seconds=0))
        self.assertEqual(g.receive(opted), respond([good, opted]))
        self.assertIsNone(g.receive(opted))
        for i in range(70):
            g.receive(replace(cue, event_id=str(i), source=f"s{i}", time_seconds=50 * i + 3))
        self.assertEqual(g.save_relationships(), before)

    def test_signal_failure_does_not_evict_or_consume_ids(self):
        for trust in (False, True):
            g = Character("g", memory_limit=1, learning=True, physiology=Profile())
            g.learn("social alarm", True)
            g.interact(Interaction(1, "met", "a", reliability=1))
            a = SocialSignal(2, "A", "a", "g", "alarm", 0.8, trust)
            b = replace(a, time_seconds=20, event_id="B")
            self.assertIsNotNone(g.receive(a))
            before = pickle.dumps(g)
            for field in ("intensity", "time_seconds"):
                for value in (Decimal("0.8"), True, math.nan, math.inf, 10**400):
                    with self.assertRaises(ValueError):
                        g.receive(replace(b, **{field: value}))
            self.assertRaises(ValueError, g.receive, replace(b, time_seconds=1))
            self.assertIsNone(g.receive(replace(b, recipient="other")))
            self.assertIsNone(g.receive(replace(b, source="g")))
            self.assertIsNone(g.receive(a))
            self.assertEqual(pickle.dumps(g), before)
            self.assertIsNotNone(g.receive(b))
            self.assertIsNone(g.receive(b))
            self.assertIsNotNone(g.receive(replace(a, time_seconds=40)))
            self.assertIsNone(g.receive(replace(b, time_seconds=60, intensity=0)))
            self.assertIsNone(g.receive(replace(b, time_seconds=80)))
            self.assertEqual(g.experience_count, 3)

    def test_mixed_retries_eviction_and_restore(self):
        control, g = (Character("g", memory_limit=2, relationship_limit=1) for _ in range(2))
        actions = [Action("allow", trust=1), Action("inspect")]
        for i in range(1, 70):
            who, previous = ("a", "b") if i % 2 else ("b", "a")
            event = Interaction(
                i, str(i), who, reliability=i % 2, recipient_id="peer" if i % 3 else None
            )
            signal = SocialSignal(i, str(i), who, "g", "alarm", 0.8, True)
            before = g.save_relationships()
            self.assertRaises(ValueError, g.interact, replace(event, other_id="g"))
            self.assertEqual(g.save_relationships(), before)
            self.assertTrue(g.interact(event))
            self.assertFalse(g.interact(event))
            self.assertIsNone(g.relationship(previous).last_time)
            self.assertRaises(ValueError, g.receive, replace(signal, time_seconds=i - 0.5))
            g.restore_relationships(g.save_relationships())
            control.interact(event)
            self.assertEqual(g.save_relationships(), control.save_relationships())
            expected = control.receive(signal)
            actual = g.receive(signal)
            self.assertEqual(actual, expected)
            if actual:
                self.assertEqual(
                    g.evaluate_actions(actual, actions, other_id=who, explain=True),
                    control.evaluate_actions(expected, actions, other_id=who, explain=True),
                )

    def test_scoring_purity_targets_and_goals(self):
        g = self.guard
        d = g.respond(Experience(0, "visit", -0.2, 0.3, True))
        for i in range(4):
            g.interact(Interaction(i, str(i), "a", benefit=1, reliability=1, harm=1))
        g.interact(Interaction(5, "lie", "b", reliability=0))
        g.set_goal(Goal("protect", progress=0.25))
        g.update_goal("protect", motivation=g.relationship("a").affinity)
        actions = [
            Action("help", goals={"protect": 1}, trust=1, threat=0.5, familiarity=0.5),
            Action("send", other_id="b", trust=1),
            Action("ask", other_id="new", affinity=1),
            Action("locked", bias=1, trust=1, available=False),
        ]
        model = OutcomeLearner([a.name for a in actions])
        token = model.record("send")

        def state():
            return (
                g.save_relationships(),
                g.save_goals(),
                g.memory,
                g.experience_count,
                g.emotion_at(0),
                g.physiology.snapshot(),
                g.expectation("visit"),
                model.save(),
            )

        before = state()
        for _ in range(3):
            result = g.evaluate_actions(
                d, actions, learner=model, influence=0.25, other_id="a", explain=True
            )
            self.assertEqual((result.best, result.excluded), ("help", ("locked",)))
            a, b, c = result.scores
            self.assertEqual(
                (a.goal_utility, a.social_utility, b.social_utility, c.social_utility),
                (0.5, 1, -1 / 3, 0),
            )
            self.assertEqual(a.social.trust, 2 / 3)
            self.assertEqual(b.social.relationship.other_id, "b")
            self.assertEqual(c.social.relationship.other_id, "new")
            for s in result.scores:
                self.assertEqual(
                    s.score, s.behavioral + s.learned + s.goal_utility + s.social_utility
                )
                self.assertEqual(len(tuple(s)), 13)
                self.assertEqual((s[0], s[1], s[-1]), (s.name, s.score, s.goals))
            self.assertIsNone(g.evaluate_actions(d, actions, other_id="a").scores[0].social)
        self.assertEqual(state(), before)
        for record, field in (
            (a, "score"),
            (a, "social_utility"),
            (a.goals[0], "contribution"),
            (a.social, "trust"),
            (a.social.relationship.direct, "count"),
        ):
            self.assertRaises(AttributeError, setattr, record, field, -1)
        self.assertEqual(result.ranked[0].name, result.best)
        self.assertEqual(pickle.loads(pickle.dumps(result)), result)
        self.assertEqual(asdict(a)["social"]["trust"], a.social.trust)
        original = deepcopy(result)
        model.resolve(token, 0)
        for active in (False, True):
            g.update_goal("protect", active=active)
            self.assertEqual(
                g.evaluate_actions(d, actions, other_id="a").scores[0].goal_utility,
                0.5 if active else 0,
            )
        g.interact(Interaction(6, "third", "c"))
        self.assertEqual(g.relationship("a").familiarity, 0)
        self.assertEqual(result, original)
        self.assertEqual(result.ranked[0], a)

    def test_eviction_removal_and_duplicate_window(self):
        g = self.guard
        for i, other in enumerate("aba"):
            g.interact(Interaction(1, str(i), other, reliability=1))
        restored = Character("g")
        restored.restore_relationships(g.save_relationships())
        for actor in (g, restored):
            actor.relationship("b")
            actor.interact(Interaction(2, "3", "c"))
            self.assertEqual(actor.relationship("b").direct.count, 0)
            actor.forget_relationship("c")
            self.assertFalse(actor.interact(Interaction(2, "3", "c")))
            for i in range(4, 64):
                actor.interact(Interaction(i, str(i), "a"))
            self.assertFalse(actor.interact(Interaction(64, "0", "b")))
            actor.interact(Interaction(64, "64", "a"))
            self.assertTrue(actor.interact(Interaction(64, "0", "b")))
            self.assertEqual(actor.relationship("b").trust, 0)
        self.assertEqual(restored.save_relationships(), g.save_relationships())

    def test_rejections_allow_retry(self):
        g = self.guard
        g.interact(Interaction(2, "prior", "a"))
        before = g.save_relationships()
        event = Interaction(3, "retry", "a")
        for key, values in (
            ("time_seconds", [-1, 1, math.nan, math.inf, True, 10**400]),
            ("event_id", ["", " " * 3, 3, "a" * 65]),
            ("other_id", ["g", "\0", "é", None]),
            ("recipient_id", ["g", "a", False]),
            ("weight", [0, -1, 1.1, Decimal("1")]),
            ("benefit", [-2, False]),
            ("harm", [-0.1, math.inf]),
            ("reliability", [2, math.nan]),
        ):
            for value in values:
                with self.assertRaises(ValueError):
                    g.interact(replace(event, **{key: value}))
        for cap in (0, True, 65, 1.5):
            self.assertRaises(ValueError, Character, "g", relationship_limit=cap)
        d = g.respond(Experience(2, "watch", 0, 0))
        for other in (None, "", "g", 3):
            self.assertRaises(
                ValueError, g.evaluate_actions, d, [Action("x", trust=-1)], other_id=other
            )
            self.assertRaises(ValueError, g.relationship, other)
        self.assertRaises(ValueError, g.forget_relationship, "missing")
        self.assertRaises(ValueError, Action, "x", affinity=math.nan)
        self.assertRaises(ValueError, Action, "x", other_id=" ")
        self.assertRaises(ValueError, SocialSignal, 1, "x", "a", "g", "alarm", 1, 1)
        self.assertEqual(g.save_relationships(), before)
        self.assertTrue(g.interact(event))

    def test_snapshot_rejects_impossible_support_and_stale_full_table(self):
        g = Character("g", relationship_limit=1)
        for t, who in enumerate("baa"):
            g.interact(Interaction(t, str(t), who, reliability=0.25))
        saved = g.save_relationships()
        for when, exposure, reliability, benefit in (
            (1, 2, 2, 0),
            (2, 2, 0.5, 0),
            (2, 1, 0.5, 0.6),
        ):
            snapshot = json.loads(saved)
            row = snapshot[5][0]
            row[1] = when
            row[2][1], row[2][3], row[2][5] = exposure, reliability, benefit
            self.assertRaises(ValueError, g.restore_relationships, json.dumps(snapshot))
            self.assertEqual(g.save_relationships(), saved)

    def test_snapshot_validation_and_count_limit(self):
        g = self.guard
        g.interact(Interaction(1, "first", "a", harm=1))
        g.interact(Interaction(2, "second", "b", recipient_id="a"))
        saved = g.save_relationships()
        for path, value in (
            ((0,), "SR00"),
            ((1,), "other"),
            ((2,), 1),
            ((3,), 0),
            ((3,), 4),
            ((5, 0, 2, 3), 0.5),
            ((4, 1), "first"),
            ((5, 1, 0), "a"),
            ((5, 1, 4), "g"),
            ((5, 1, 1), 0),
            ((5, 0, 2, 0), True),
            ((5, 0, 2, 6), 2),
            ((5, 1, 3, 3), math.nan),
            ((5, 0, 2, 0), 2**53),
        ):
            snapshot = json.loads(saved)
            target = snapshot
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            self.assertRaises(ValueError, g.restore_relationships, json.dumps(snapshot))
            self.assertEqual(g.save_relationships(), saved)
        snapshot = json.loads(saved)
        snapshot[4] = list(map(str, range(64)))
        snapshot[5][0][2][0] = 2**53 - 1
        g.restore_relationships(json.dumps(snapshot))
        before = g.save_relationships()
        self.assertRaises(ValueError, g.interact, Interaction(3, "retry", "a"))
        self.assertEqual(g.save_relationships(), before)
        self.assertTrue(g.interact(Interaction(3, "retry", "b")))


class Actions(unittest.TestCase):
    def setUp(self):
        self.guard = Character("guard", learning=True, physiology=Profile())
        self.decision = self.guard.respond(Experience(1, "cargo", -0.2, 0.3, True, danger=0.6))

    def test_score_record_and_legacy_view(self):
        values = ("a", 0.5, 0.1, 0.2, -0.1, 0.05, 0.15, 0.0, 0.1, 0.0, None)
        score = ActionScore(*values)
        self.assertEqual(tuple(score), (*values, 0.0, ()))
        self.assertEqual(score[::-2], tuple(score)[::-2])
        self.assertRaises(IndexError, score.__getitem__, 13)
        self.assertRaises(IndexError, score.__getitem__, -14)
        self.assertNotEqual(score, tuple(score))
        self.assertRaises(TypeError, hash, score)
        self.assertEqual(copy(score), score)
        social = replace(score, social_utility=0.25)
        self.assertEqual(social[:], score[:])
        self.assertNotEqual(social, score)
        self.assertEqual(ActionScore(**asdict(social)), social)
        self.assertEqual(len(fields(score)), 15)
        self.assertEqual(score.__getstate__(), (None, asdict(score)))
        for field in fields(score):
            self.assertRaises(AttributeError, setattr, score, field.name, None)
            self.assertRaises(AttributeError, delattr, score, field.name)

    def test_zero_contributions_preserve_sign_and_type(self):
        d = replace(self.decision, cooperation=-0.0, initiative=1)
        action = Action("wait", initiative=0, withdrawal=-0.0)
        (s,) = self.guard.evaluate_actions(d, [action]).scores
        self.assertIs(type(s.initiative), int)
        self.assertEqual(math.copysign(1, s.cooperation), -1)
        self.assertEqual(math.copysign(1, s.withdrawal), -1)

    def test_eligibility_and_stable_ranking(self):
        evaluate = self.guard.evaluate_actions
        locked = Action("locked", bias=1, available=False)
        for actions in ([], [locked]):
            result = evaluate(self.decision, actions)
            self.assertIsNone(result.best)
            self.assertEqual(result.ranked, ())
        a, b = Action("z", bias=-0.5), Action("a", bias=-0.5)
        result = evaluate(self.decision, [locked, Action("last", bias=-1), a, b])
        self.assertEqual(result.excluded, ("locked",))
        self.assertEqual(result.best, "z")
        self.assertEqual([s.name for s in result.ranked], ["z", "a", "last"])
        self.assertEqual([s.name for s in result.scores], ["last", "z", "a"])
        self.assertIsNone(result.scores[0].probability)
        self.assertEqual(evaluate(self.decision, [locked, a]).best, "z")
        closer = replace(b, bias=math.nextafter(-0.5, 0))
        self.assertEqual(evaluate(self.decision, [a, closer]).best, "a")

    def test_explanation_and_explicit_learning(self):
        model = OutcomeLearner("abc", memory_limit=2, decay=True)
        token = model.record("c", context="gate")
        model.record("b", 1, "port")
        options = [Action("a", bias=0.1), Action("b"), Action("c", available=False)]
        guard, d = self.guard, self.decision

        def state():
            return (
                guard.memory,
                guard.emotion_at(1),
                guard.physiology.snapshot(),
                guard.expectation("cargo"),
                model.save(),
            )

        before = state()
        prior = model.predict("port", "ab")
        self.assertEqual(
            guard.evaluate_actions(d, options, learner=model, context="port").best, "a"
        )
        for _ in range(5):
            result = guard.evaluate_actions(
                d, options, learner=model, context="port", influence=0.5
            )
            self.assertEqual(result.best, "b")
            self.assertEqual(result.ranked[0].probability, prior.probabilities["b"])
            self.assertEqual(result.ranked[0].learned, 0.5 * prior.probabilities["b"])
        self.assertEqual(state(), before)
        self.assertEqual((guard.experience_count, guard.physiology.time), (1, 1))
        # The game executes a different action and receives its result later
        executed = model.record("a", context="port")
        self.assertIsNone(model.predict("port").feedback)
        saved = model.save()
        self.assertRaises(ValueError, model.resolve, executed, math.inf)
        self.assertEqual(model.save(), saved)
        model.resolve(executed, -1)
        self.assertRaises(ValueError, model.resolve, executed, 1)
        forecast = model.predict("port")
        self.assertEqual(
            (forecast.previous, forecast.feedback, forecast.observations), ("a", -1, 2)
        )
        model.resolve(token, 0)
        self.assertEqual(guard.expectation("cargo").observations, 1)

    def test_contributions(self):
        a = Action(
            "inspect",
            bias=-0.2,
            self_preservation=1,
            cooperation=-1,
            hesitation=0.5,
            avoidance=-0.4,
            withdrawal=0.2,
            initiative=0.7,
        )
        d = self.decision
        model = OutcomeLearner(["inspect", "pass"])
        (s,) = self.guard.evaluate_actions(d, [a], learner=model, influence=0.3).scores
        self.assertEqual(s.probability, 1)
        self.assertEqual(s.bias, -0.2)
        total = s.bias
        for field in (
            "self_preservation",
            "cooperation",
            "hesitation",
            "avoidance",
            "withdrawal",
            "initiative",
        ):
            contribution = getattr(s, field)
            self.assertEqual(contribution, getattr(d, field) * getattr(a, field))
            total += contribution
        self.assertEqual(s.score, total + s.learned)

    def test_forecast_order_and_close_scores(self):
        guard = Character("guard", learning=True)
        d = guard.respond(Experience(0, "cue", 0, 0))
        options = [
            Action("a", bias=0.1),
            Action("b", bias=0.02, self_preservation=0.8),
            Action("c", bias=-1),
        ]
        for names in ("abc", "cba"):
            model = OutcomeLearner(names)
            for _ in range(3):
                model.record("c", 1.0)
            result = guard.evaluate_actions(d, options, learner=model, influence=0.3)
            self.assertEqual(result.scores[0].score, result.scores[1].score)
            self.assertEqual(result.best, "a")
            reverse = guard.evaluate_actions(d, reversed(options), learner=model, influence=0.3)
            self.assertEqual(reverse.scores, result.scores[::-1])
            self.assertEqual(reverse.best, "b")
            self.assertEqual(tuple(model.predict(available="bac").probabilities), tuple("bac"))
            self.assertRaises(ValueError, model.predict, "", "cc")
            self.assertRaises(ValueError, model.predict, "", "cx")

    def test_changing_availability_preserves_feedback_and_eviction(self):
        guard, d = self.guard, self.decision
        model = OutcomeLearner("abc", memory_limit=2)
        expired = model.record("c", context="old")
        first = model.record("b", context="port")
        before = model.save()
        a, b = Action("a"), Action("b", bias=0.05)
        locked = replace(b, available=False)
        evaluate = guard.evaluate_actions
        expected = evaluate(d, [a, b], learner=model, context="port", influence=1)
        self.assertEqual(expected.best, "a")
        self.assertEqual(evaluate(d, [a, b], learner=model, context="port").best, "b")
        only = evaluate(d, [a, locked], learner=model, context="port", influence=1)
        self.assertEqual(only.scores, evaluate(d, [a], learner=model, influence=1).scores)
        self.assertIsNone(evaluate(d, [locked], learner=model, context="port").best)
        self.assertEqual(evaluate(d, [a, b], learner=model, context="old").best, "b")
        self.assertRaises(ValueError, evaluate, d, [a, a], learner=model)
        self.assertEqual(evaluate(d, [a, b], learner=model, context="port", influence=1), expected)
        self.assertEqual(model.save(), before)
        self.assertEqual(guard.experience_count, 1)
        self.assertEqual(guard.replay(guard.memory, decisions=True), [d])

        model.record("a", 0, "road")
        self.assertRaises(ValueError, model.resolve, expired, 1)
        second = model.record("a", context="port")
        model.record("c", 0, "port")
        model = OutcomeLearner.restore(model.save())
        model.resolve(second, -1)
        model.resolve(first, 1)
        self.assertRaises(ValueError, model.resolve, second, 0)
        p = model.predict("port")
        self.assertEqual((p.previous, p.observations, p.feedback), ("c", 3, 0))
        self.assertEqual(p.evidence, {"a": 1, "b": 1, "c": 0})
        self.assertEqual(p.expected, {"a": -0.5, "b": 0.5, "c": None})

    def test_invalid_actions_and_forecasts(self):
        for name in ("", " \t", "a\0b", 1, None):
            self.assertRaises(ValueError, Action, name)
        self.assertRaises(ValueError, Action, "a", available=1)
        guard, d = self.guard, self.decision
        a = Action("a")
        m = OutcomeLearner("ab")
        m.record("a")
        saved = m.save()
        for bad in (True, Decimal("0.1"), "1", math.nan, math.inf, -1.1, 1.1):
            self.assertRaises(ValueError, Action, "bad", bias=bad)
            self.assertRaises(ValueError, Action, "bad", avoidance=bad, available=False)
            self.assertRaises(ValueError, guard.evaluate_actions, replace(d, initiative=bad), [a])
            self.assertRaises(ValueError, guard.evaluate_actions, d, [a], learner=m, influence=bad)
        self.assertRaises(ValueError, guard.evaluate_actions, d, [a, replace(a, available=False)])
        self.assertRaises(ValueError, guard.evaluate_actions, d, [Action("c")], learner=m)
        self.assertRaises(ValueError, guard.evaluate_actions, d, [a], influence=0.2)
        self.assertRaises(ValueError, guard.evaluate_actions, d, [a], context=None)
        self.assertRaises(
            TypeError, guard.evaluate_actions, d, [a], learner=PreferenceLearner("ab")
        )
        self.assertRaises(TypeError, guard.evaluate_actions, d, {a})
        self.assertRaises(TypeError, guard.evaluate_actions, d, ["a"])
        self.assertRaises(
            ValueError, Character("off").evaluate_actions, d, [a], learner=m, influence=1
        )
        self.assertEqual(guard.evaluate_actions(d, [a], learner=m, influence=1).best, "a")
        self.assertEqual(m.save(), saved)
        self.assertEqual(guard.experience_count, 1)

    def test_response_changes_the_recommendation(self):
        actions = [Action("inspect", avoidance=1), Action("pass", bias=0.38)]

        def choose(caution=0.5, pressure=0, prior=None):
            actor = Character("guard", Personality(caution=caution))
            actor.advance(0)
            event = Experience(30, "delivery", 0, 0.12, danger=0.4)
            if prior is not None:
                actor.observe(replace(event, time_seconds=10, consequence=prior))
            actor.advance(30, demand=pressure)
            return actor.evaluate_actions(actor.respond(event), actions).best

        self.assertEqual(choose(), "pass")
        self.assertEqual(choose(caution=1), "inspect")
        self.assertEqual(choose(pressure=1), "inspect")
        self.assertEqual(choose(prior=-1), "inspect")
        self.assertEqual(choose(prior=1), "pass")


class Goals(unittest.TestCase):
    def setUp(self):
        self.guard = Character("guard", learning=True, physiology=Profile())
        self.d = self.guard.respond(Experience(1, "cargo", 0, 0.2, True, danger=0.4))
        self.guard.set_goal(Goal("work", 0.8, progress=0.25))

    def test_interruptions_and_external_completion(self):
        guard = self.guard
        options = [Action(k, goals={k: 1}) for k in ("work", "safety", "rescue")]

        def best():
            return guard.evaluate_actions(self.d, options).best

        guard.set_goal(Goal("safety", motivation=0.2))
        self.assertEqual(best(), "work")
        guard.update_goal("safety", motivation=0.8)
        self.assertEqual(best(), "safety")
        guard.set_goal(Goal("rescue", 0.8))
        self.assertEqual(best(), "safety")
        guard.update_goal("rescue", priority=1)
        self.assertEqual(best(), "rescue")
        guard.update_goal("rescue", active=False)
        self.assertEqual(best(), "safety")
        guard.remove_goal("rescue")
        guard.update_goal("safety", progress=1)
        self.assertEqual(best(), "work")
        self.assertEqual(guard.goals, (Goal("work", 0.8, progress=0.25),))
        guard.update_goal("work", progress=0.75, active=False)
        self.assertEqual(guard.goals[0].effective_priority, 0)
        guard.update_goal("work", progress=0.5, active=True)
        guard.update_goal("work", progress=0.5, active=True)
        self.assertEqual(guard.goals[0].effective_priority, 0.4)
        guard.update_goal("work", active=False)
        guard.update_goal("work", progress=1)
        self.assertFalse(guard.goals)
        self.assertRaises(ValueError, guard.update_goal, "work", progress=1)

    def test_signed_explanations_and_delayed_feedback(self):
        guard = self.guard
        guard.set_goal(Goal("aid", motivation=0.5))
        guard.set_goal(Goal("other"))
        model = OutcomeLearner("abc", memory_limit=2)
        token = model.record("b", context="dock")
        model.record("a", 1, "gate")
        options = [
            Action("a", bias=-0.5, avoidance=0.2, goals={"work": 0.5, "aid": -1}),
            Action("b", bias=-1, goals={"missing": 1, "aid": 0}),
            Action("c", available=False, goals={"other": 1}),
        ]
        before = guard.save_goals(), guard.memory, guard.physiology.snapshot(), model.save()
        for explain in (True, False, True):
            r = guard.evaluate_actions(
                self.d, options, learner=model, influence=0.2, explain=explain
            )
            a, b = r.scores
            self.assertEqual((r.best, r.excluded), ("a", ("c",)))
            self.assertLess(a.score, 0)
            self.assertEqual((b.goal_utility, b.goals), (0, ()))
            self.assertEqual(a.score, a.behavioral + a.learned + a.goal_utility)
            self.assertEqual(a.learned, 0.2 * a.probability)
            work = 0.8 * 0.75
            self.assertEqual(a.goal_utility, work * 0.5 - 0.5)
            details = (
                GoalContribution("aid", 0.5, -1, -0.5),
                GoalContribution("work", work, 0.5, work * 0.5),
            )
            self.assertEqual(a.goals, details if explain else ())
        self.assertEqual(
            before, (guard.save_goals(), guard.memory, guard.physiology.snapshot(), model.save())
        )
        guard.update_goal("work", progress=0.9)
        self.assertEqual(model.save(), before[-1])
        model.resolve(token, -1)
        self.assertEqual(guard.goals[-1].progress, 0.9)

    def test_order_bounds_and_irrelevant_goals(self):
        actor = self.guard
        weights = {"c": 2**-54, "b": -1, "a": 1}
        action = Action("x", goals=weights)
        weights.clear()
        neutral = Action("y")
        evaluate = actor.evaluate_actions
        self.assertEqual(evaluate(self.d, [action]).scores[0].score, 0)
        for key in "cba":
            actor.set_goal(Goal(key))
        result = evaluate(self.d, [neutral, action])
        self.assertEqual(result.best, "x")
        self.assertEqual(result.scores[1].score, 2**-54)
        actor.remove_goal("work")
        self.assertEqual(evaluate(self.d, [neutral, action]), result)
        for sign in (-1, 1):
            option = Action("sum", goals={"a": sign, "b": sign, "c": -0.75 * sign})
            entry = evaluate(self.d, [option], explain=True).scores[0]
            self.assertEqual(sum(g.contribution for g in entry.goals), sign * 1.25)
            self.assertEqual(entry.score, sign)
        actor.update_goal("c", active=False)
        self.assertEqual(evaluate(self.d, [neutral, action]).best, "y")
        self.assertEqual(evaluate(self.d, [replace(action, available=False)]).scores, ())

    def test_replay_uses_memory_and_explicit_goal_changes(self):
        events = [
            Experience(0, "delivery", 0, 0.1, consequence=-1),
            Experience(10, "delivery", 0, 0.2, danger=0.5),
        ]
        options = [Action("hide", goals={"safety": 1}), Action("wait", bias=0.4)]

        def run(caution, recall=True):
            actor = Character("guard", Personality(caution=caution))
            actor.set_goal(Goal("safety", motivation=0))
            actor.respond(events[0])
            actor.update_goal("safety", progress=0.1)
            d = actor.respond(events[1], recall=recall)
            actor.update_goal("safety", motivation=d.self_preservation)
            return actor.evaluate_actions(d, options), actor.save_goals()

        result, state = run(1)
        self.assertEqual(run(1), (result, state))
        self.assertGreater(result.scores[0].score, run(0)[0].scores[0].score)
        self.assertGreater(result.scores[0].score, run(1, False)[0].scores[0].score)
        actor = Character("guard", Personality(caution=1))
        decision = actor.replay(events, decisions=True)[-1]
        self.assertFalse(actor.goals)
        actor.restore_goals(state)
        self.assertEqual(actor.evaluate_actions(decision, options), result)

    def test_validation_and_atomic_restore(self):
        guard = self.guard
        guard.update_goal("work", active=False)
        saved = guard.save_goals()
        for name in ("", " ", "a\0", "\t", "x" * 65, "é", 1, None):
            self.assertRaises(ValueError, Goal, name)
            self.assertRaises(ValueError, Action, "bad", goals={name: 1})
        for x in (math.nan, math.inf, 1.01, True, Decimal("0.5"), None):
            self.assertRaises(ValueError, Action, "bad", goals={"work": x})
            for field in ("priority", "motivation", "progress"):
                self.assertRaises(ValueError, guard.update_goal, "work", **{field: x})
        self.assertRaises(ValueError, guard.update_goal, "work", progress=1, priority=-1)
        self.assertRaises(ValueError, guard.update_goal, "work", active=0)
        self.assertRaises(ValueError, guard.update_goal, "missing", active=True)
        self.assertRaises(ValueError, guard.update_goal, "work")
        self.assertRaises(ValueError, guard.remove_goal, "absent")
        self.assertRaises(ValueError, guard.set_goal, Goal("work"))
        self.assertRaises(ValueError, guard.set_goal, Goal("done", progress=1))
        self.assertRaises(ValueError, Action, "bad", goals=(("a", 0), ("a", 1)))
        row = ["x", 1, 1, 0, True]
        for rows in (
            [row, row],
            [row, ["y", 0, 1, 1, False]],
            [row[:-1]],
            [[1, 1, 0, 0, False]],
            [["x", 1, math.nan, 0, True]],
        ):
            self.assertRaises(ValueError, guard.restore_goals, json.dumps(["SG01", rows]))
        for value in ("{", "null", '["SG02", []]'):
            self.assertRaises(ValueError, guard.restore_goals, value)
        self.assertEqual(guard.save_goals(), saved)
        for i in range(63):
            guard.set_goal(Goal(str(i)))
        self.assertRaises(ValueError, guard.set_goal, Goal("extra"))
        self.assertRaises(ValueError, Action, "bad", goals={str(i): 0 for i in range(65)})
        guard.restore_goals(saved)
        self.assertEqual(guard.save_goals(), saved)


class OutcomeLearning(unittest.TestCase):
    def test_invalid_influence_is_safe_to_retry(self):
        event = Experience(1, "inspect", 0, 0.1, adverse_outcome=True, location="port")
        actor = Character("guard", learning=True, physiology=Profile())
        actor.advance(-1)
        actor.advance(0, demand=0.5)
        model = OutcomeLearner(["inspect", "pass"])
        pending = model.record("pass", context="gate")

        def state():
            return (
                actor.memory,
                actor.emotion_at(0),
                actor.physiology.time,
                actor.physiology.snapshot(),
                actor.expectation("inspect"),
                model.save(),
            )

        before = state()
        for value in (Decimal("0.2"), True, "0.2", None, math.nan, math.inf, -0.1, 1.1):
            self.assertRaises(ValueError, actor.respond_choice, event, model, influence=value)
            self.assertEqual(state(), before)
        actor.respond_choice(event, model, influence=0.2)
        self.assertEqual(actor.experience_count, 1)
        self.assertEqual(actor.expectation("inspect").observations, 1)
        self.assertEqual(model.predict("port").observations, 1)
        model.resolve(pending, 0)

    def test_choice_inputs_must_support_float_arithmetic(self):
        value = Decimal("0.2")
        event = Experience(1, "a", 0, 0)
        for field in ("time_seconds", "arousal_delta", "weight", "control", "stimulus"):
            self.assertRaises(ValueError, replace, event, **{field: value})
        self.assertRaises(ValueError, Personality, affiliation=value)
        self.assertRaises(ValueError, Personality, valence_sensitivity=value)

    def test_commit_uses_full_prior_without_displacing_pending_feedback(self):
        m = OutcomeLearner("abc", memory_limit=2)
        first = m.record("a", context="gate")
        second = m.record("b", context="port")
        guard = Character("guard", learning=True)
        event = Experience(0, "a", 0, 0, location="gate")
        snapshot = m.save()
        prior = m.predict("gate")
        for _ in range(3):
            self.assertEqual(m.predict("new", "ab").probabilities, {"a": 0.5, "b": 0.5})
            m.predict("gate", "bc")
        self.assertEqual(m.save(), snapshot)
        self.assertEqual(
            guard.respond_choice(event, m, influence=1).initiative, prior.probabilities["a"]
        )
        guard.respond_choice(replace(event, adverse_outcome=True), m, influence=1)
        self.assertEqual(guard.expectation("a").observations, 1)
        self.assertEqual(m.predict("gate").observations, 3)
        self.assertIsNone(m.predict("gate").feedback)
        self.assertEqual([t for t, _ in json.loads(m.save())[-1]], [first, second])
        m = OutcomeLearner.restore(m.save())
        m.resolve(second, 0)
        m.resolve(first, -1)
        self.assertEqual(m.predict("port").feedback, 0)
        self.assertEqual(m.predict("gate").evidence["a"], 1)

    def test_rejected_operations_preserve_both_states(self):
        m = OutcomeLearner("ab", memory_limit=1)
        expired = m.record("a")
        token = m.record("b")
        before = m.save()
        m = OutcomeLearner.restore(before)
        for t, value in ((expired, 1), (token, float("nan")), (token, 1.1), (True, 0)):
            self.assertRaises(ValueError, m.resolve, t, value)
            self.assertEqual(m.save(), before)
        m.resolve(token, 0)
        actor = Character("guard", learning=True, physiology=Profile())
        actor.advance(1)
        event = Experience(0, "a", 0, 0.1, consequence=1)
        before = m.save()
        self.assertRaises(ValueError, actor.respond_choice, event, m, influence=1)
        self.assertEqual(m.save(), before)
        data = json.loads(before)
        data[4] = data[5][0][1]["token"] = 2**53 - 1
        full = OutcomeLearner.restore(json.dumps(data))
        before = full.save()
        self.assertRaises(
            ValueError, actor.respond_choice, replace(event, time_seconds=2), full, influence=1
        )
        self.assertEqual(full.save(), before)
        self.assertEqual((actor.experience_count, actor.physiology.time), (0, 1))

    def test_invalid_snapshot_cannot_reopen_completed_feedback(self):
        for decay in (False, True):
            m = OutcomeLearner("ab", decay=decay)
            first = m.record("a")
            m.resolve(first, 1)
            for _ in range(7):
                m.record("a", 1)
            last = m.record("b")
            saved = m.save()
            data = json.loads(saved)
            data[-1].insert(0, [first, ["", "a"]])
            self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(data))
            restored = OutcomeLearner.restore(saved)
            self.assertEqual(restored.predict(), m.predict())
            self.assertRaises(ValueError, restored.resolve, first, -1)
            restored.resolve(last, 0)

        for bad in (saved[:-1], saved.replace("SO01", "SO02")):
            self.assertRaises(ValueError, OutcomeLearner.restore, bad)
        data = json.loads(saved)
        del data[5][0][1]["traces"]["a"]["gain"]
        self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(data))

    def test_discounted_support_at_saturation_and_count_limit(self):
        m = OutcomeLearner("ab", decay=True)
        for _ in range(1000):
            m.record("a", 1)
        data = json.loads(m.save())
        context = data[5][0][1]
        trace = context["traces"]["a"]
        limit = 2**53 - 1
        data[4] = context["n"] = context["run"] = context["token"] = limit
        trace["count"] = trace["when"] = limit
        trace["transitions"]["a"] = context["repeats"] = limit - 1
        restored = OutcomeLearner.restore(json.dumps(data))
        self.assertEqual(restored.predict().evidence, m.predict().evidence)
        trace["support"] = math.nextafter(trace["support"], math.inf)
        self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(data))

    def test_outstanding_feedback_shares_the_history_bound(self):
        for decay in (False, True):
            m = OutcomeLearner("ab", memory_limit=2, decay=decay)
            first, second = m.record("a"), m.record("a")
            for _ in range(9):
                m.record("a", 1)
            data = json.loads(m.save())
            trace = data[5][0][1]["traces"]["a"]
            trace["support"] = math.nextafter(trace["support"], math.inf)
            self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(data))
            for token in (second, first):
                restored = OutcomeLearner.restore(m.save())
                m.resolve(token, -1)
                restored.resolve(token, -1)
                self.assertEqual(restored.save(), m.save())

    def test_independent_evidence_and_delayed_feedback(self):
        m = OutcomeLearner("abc")
        first = m.predict()
        self.assertAlmostEqual(first.entropy, math.log(3))
        token = m.record("b")
        self.assertIsNone(m.predict().feedback)
        before = m.predict()
        m.record("b", 0)
        m = OutcomeLearner.restore(m.save())
        m.resolve(token, -1)
        self.assertEqual(m.predict().feedback, 0)
        self.assertEqual(m.predict().evidence["b"], 1)
        self.assertEqual(m.predict().expected["b"], -0.5)
        self.assertIsNone(before.expected["b"])
        self.assertRaises(ValueError, m.resolve, token, 1)
        m.record("a", 1)
        self.assertEqual(m.predict().evidence["b"], 2)
        self.assertEqual(m.predict().evidence["a"], 0)
        self.assertIsNone(m.predict().expected["a"])
        self.assertEqual(m.predict("new"), first)
        self.assertEqual(m.predict(available="c").probabilities, {"c": 1})

    def test_replay_reversal_and_bounds(self):
        for decay in (True, False):
            m = OutcomeLearner("abcde", memory_limit=2, decay=decay)
            old = m.record("a", context="old")
            m.record("b", context="other")
            for _ in range(50):
                m.record("d", 1)
            self.assertRaises(ValueError, m.resolve, old, 0)
            self.assertEqual(m.predict("old").observations, 0)
            self.assertGreater(m.predict().probabilities["d"], 0.9)
            copy = OutcomeLearner.restore(m.save())
            self.assertRaises(ValueError, copy.resolve, old, 0)
            for _ in range(50):
                for learner in (m, copy):
                    learner.record("e", 1)
                self.assertEqual(m.predict(), copy.predict())
                self.assertAlmostEqual(sum(m.predict().probabilities.values()), 1)
            self.assertGreater(m.predict().probabilities["e"], 0.9)
            self.assertEqual(m.save(), copy.save())
            data = json.loads(m.save())
            self.assertLessEqual(len(data[5]), 2)
            data[5][0][1]["n"] = -1
            self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(data))
            self.assertRaises(ValueError, m.record, "a", float("nan"))
            self.assertRaises(ValueError, m.predict, "", ["b", "b"])
            self.assertRaises(ValueError, m.predict, "", [])

    def test_character_uses_only_prior_choices(self):
        m = OutcomeLearner(["fight", "run"])
        event = Experience(0, "fight", 0, 0, consequence=-1, location="port")
        actor = Character("off")
        self.assertRaises(ValueError, actor.respond_choice, event, m, influence=Decimal("0.2"))
        self.assertEqual(actor.experience_count, 0)
        disabled = actor.respond_choice(event, m, influence=0)
        self.assertEqual(disabled, Character("off").respond(event))
        guard = Character("guard", learning=True)
        prior = guard.respond_choice(event, m, influence=1)
        self.assertEqual(prior.initiative, 0.5)
        prediction = m.predict("port")
        self.assertLess(prediction.probabilities["fight"], 0.5)
        self.assertEqual(prediction.observations, 1)
        self.assertEqual(guard.experience_count, 1)
        next_event = replace(event, time_seconds=1, consequence=1)
        later = guard.respond_choice(next_event, m, influence=1)
        self.assertEqual(later.initiative, prediction.probabilities["fight"])
        self.assertLess(later.appraisal.expected_consequence, 0)


class Simulation(unittest.TestCase):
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
                # Zero immediate effects isolate memory from residual emotion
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
        self.assertEqual(encounter([-1], place="harbor"), fresh)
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
        # A frightening but explicitly harmless experience is one neutral outcome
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
        c.measure(Measurement(380, "load", 0.1, True, followup=True))
        self.assertLess(c.expectation(label).influence, after.influence)
        self.assertEqual(agents[1].expectation(label).observations, 0)


if __name__ == "__main__":
    unittest.main()
