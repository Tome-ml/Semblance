import json
import math
import pickle
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from decimal import Decimal

from semblance import (
    Action,
    Character,
    Experience,
    Goal,
    Interaction,
    OutcomeLearner,
    Profile,
    SocialSignal,
)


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


if __name__ == "__main__":
    unittest.main()
