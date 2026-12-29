import json
import math
import unittest
from decimal import Decimal
from random import Random
from struct import pack

from semblance import (
    Action,
    Character,
    Experience,
    Goal,
    Interaction,
    Measurement,
    OutcomeLearner,
    Personality,
    Profile,
    SocialSignal,
)
from semblance._snapshot import _checksum


class State(unittest.TestCase):
    def test_time_conversion_preserves_pending_feedback(self):
        actor = Character("guard", adaptation=True, physiology=Profile())
        actor.respond(Experience(0, "bell", 0, 0, adaptation_id=1))
        snapshot = actor.save()
        for when in (True, Decimal("1"), 2**53 + 1):
            with self.subTest(when=when):
                self.assertRaises(ValueError, actor.advance, when)
                self.assertRaises(ValueError, actor.advance_physiology, when)
                self.assertRaises(ValueError, actor.context, "gate", when, 0)
                self.assertRaises(ValueError, Measurement, when, "gate", 0.1)
                self.assertRaises(ValueError, Interaction, when, "e", "peer")
                self.assertRaises(ValueError, Experience, when, "bell", 0, 0)
                self.assertRaises(ValueError, actor.resolve_adaptation, 1, when, False)
                self.assertEqual(actor.save(), snapshot)
        actor.resolve_adaptation(1, 2**53, False)
        self.assertEqual(actor.adaptation_at("bell", 2**53).observations, 1)

    def test_cross_backend_continuation(self):
        from semblance.character import Character as Reference
        from semblance.learning.outcomes import OutcomeLearner as ReferenceLearner

        if Character is Reference:
            return
        actors = [
            cls(
                "guard",
                memory_limit=5,
                learning=True,
                adaptation=True,
                physiology=Profile(),
                relationship_limit=2,
            )
            for cls in (Reference, Character)
        ]
        models = [
            cls(["pass", "wait"], memory_limit=3, decay=True)
            for cls in (ReferenceLearner, OutcomeLearner)
        ]
        rng = Random(801)
        actions = (
            Action("wait", self_preservation=0.5),
            Action("pass", initiative=0.2, trust=0.4, other_id="Ada"),
        )
        for t in range(1, 301):
            who = str(t % 4)
            event = Experience(t, "gate", 0, 0.2, danger=rng.random(), adaptation_id=t)
            signal = SocialSignal(t, str(t), "Ada", "guard", "reassurance", 0.5)
            scores = []
            for actor, model in zip(actors, models, strict=True):
                if t > 1:
                    actor.resolve_adaptation(t - 1, t, bool(t % 2))
                    model.resolve(t - 1, 0.75)
                actor.interact(Interaction(t, str(t), who, reliability=0.3))
                actor.receive(signal)
                d = actor.respond(event)
                ranked = actor.evaluate_actions(
                    d, actions, learner=model, influence=0.1, explain=True
                ).ranked
                scores.append(ranked)
                model.record(ranked[-1].name, context=who)
            self.assertEqual(scores[0], scores[1])
            self.assertEqual(actors[0].inspect(), actors[1].inspect())
            if t % 7 == 0:
                for pair in (actors, models):
                    a, b = pair
                    pair[0], pair[1] = type(a).restore(b.save()), type(b).restore(a.save())
                    self.assertEqual(pair[0].save(), b.save())
                    self.assertEqual(
                        json.loads(pair[1].save()) if pair is models else pair[1].save(),
                        json.loads(a.save()) if pair is models else a.save(),
                    )

    def test_mixed_continuation(self):
        rng = Random(4107)
        actions = (Action("wait", trust=0.4), Action("ask", goals={"safe": 0.3}, avoidance=0.5))
        for learning in (False, True):
            for limit in (None, 1, 7):

                def create():
                    actor = Character(
                        "guard",
                        Personality(caution=0.8),
                        learning=learning,
                        memory_limit=limit,
                        relationship_limit=3,
                        physiology=Profile(),
                        recall_outcomes=learning,
                        adaptation=True,
                    )
                    actor.set_goal(Goal("safe"))
                    return actor

                a, b = create(), create()
                models = [OutcomeLearner(["wait", "ask"], memory_limit=5) for _ in range(2)]
                for i in range(1, 91):
                    who, key, now = str(rng.randrange(5)), str(i), i * 72.0
                    tag = rng.choice((0, i))
                    active = rng.random() < 0.8
                    outcome = rng.choice((None, True, False))
                    action = rng.choice(actions).name
                    sample = Measurement(now, who, rng.random(), True)
                    evidence = Interaction(
                        now, key, who, harm=rng.random(), recipient_id="Ada" if i % 2 else None
                    )
                    signal = SocialSignal(now, key, who, "guard", "alarm", rng.random())
                    event = Experience(
                        now,
                        "door",
                        -0.1,
                        0.2,
                        outcome,
                        danger=rng.random(),
                        other_id=who,
                        adaptation_id=tag,
                    )
                    results = []
                    for actor, model in zip((a, b), models, strict=True):
                        actor.set_adaptation(True)
                        for t in actor.inspect().adaptations if i % 4 else ():
                            if t.pending_id is not None:
                                actor.resolve_adaptation(t.pending_id, now, bool(i % 2))
                        actor.advance(now, demand=0.2, exertion=0.3)
                        actor.measure(sample)
                        actor.context(who, now, 0.5)
                        actor.update_goal("safe", progress=(i % 8) / 8, active=active)
                        actor.interact(evidence)
                        actor.receive(signal)
                        d = actor.respond(event)
                        actor.learn("report", bool(i % 2), witnessed=True)
                        results.append(
                            actor.evaluate_actions(
                                d,
                                actions,
                                other_id=who,
                                explain=True,
                                learner=model,
                                influence=0.1 if learning else 0,
                            )
                        )
                        for token, _, _ in model.pending_feedback():
                            model.resolve(token, 0.75)
                        model.record(action, context=who)
                        if i % 11 == 0:
                            actor.reset_adaptation("door")
                        actor.set_adaptation(active)
                    self.assertEqual(results[0], results[1])
                    before = b.save()
                    self.assertEqual(a.save(), before)
                    b.inspect()
                    b = Character.restore(before)
                    self.assertEqual(b.save(), before)
                    self.assertEqual(b.memory, a.memory)
                    self.assertFalse(b.interact(evidence))
                    self.assertIsNone(b.receive(signal))
                    models[1] = OutcomeLearner.restore(models[1].save())
                    self.assertEqual(models[0].save(), models[1].save())
                b.remove_goal("safe")
                self.assertTrue(a.goals)

    def test_reject_corrupt_character(self):
        self.assertRaises(ValueError, Character, "guard", memory_limit=True)
        g = Character("guard", memory_limit=4, adaptation=True)
        g.set_goal(Goal("protect"))
        g.context("first", 1, 0.3)
        g.context("other", 2, 0.2)
        g.observe(Experience(1, "bell", 0, 0, adaptation_id=1))
        g.observe(Experience(2, "door", 0, 0, adaptation_id=2))
        data = g.save()
        self.assertRaisesRegex(ValueError, "revision", Character.restore, b"SC99" + data[4:])
        self.assertRaises(TypeError, Character.restore, "SC03")
        self.assertRaisesRegex(ValueError, "boolean", Character("guard", learning=2).save)
        for end in (0, 4, 13, len(data) - 1):
            self.assertRaises(ValueError, Character.restore, data[:end])
        for index, replacement in (
            (4, b"\xff" * 8),
            (12, b"     "),
            (17, b"\x02"),
            (19, b"\xff" * 8),
            (27, b"\xff" * 8),
            (35, pack("<d", math.nan)),
            (43, pack("<d", math.inf)),
            (data.index(b"other"), b"first"),
            (data.index(b"protect") + 7, pack("<d", -1)),
            (data.index(b"door", data.index(b"door") + 1), b"bell"),
            (len(data) - 24, pack("<Q", 1)),
            (len(data) - 32, pack("<d", 0.5)),
            (len(data) - 40, pack("<d", 1)),
            (len(data) - 48, pack("<d", -1)),
            (len(data) - 8, b"extra"),
        ):
            raw = bytearray(data[:-8])
            raw[index : index + len(replacement)] = replacement
            with self.subTest(index=index):
                self.assertRaises(ValueError, Character.restore, bytes(raw) + _checksum(raw))
                self.assertEqual(g.save(), data)

    def test_measurement_limit_does_not_consume_sample(self):
        c = Character("test", learning=True, physiology=Profile())
        c.measure(Measurement(0, "gate", 0.5, True))
        c.learn("physiology/recovery/gate", True)
        data = bytearray(c.save()[:-8])
        index = data.index(b"physiology/recovery/gate") + len(b"physiology/recovery/gate") + 16
        data[index : index + 8] = pack("<Q", 2**53 - 1)
        c = Character.restore(bytes(data) + _checksum(data))
        before = c.save()
        self.assertRaises(ValueError, c.measure, Measurement(60, "gate", 0.4, True, followup=True))
        self.assertEqual(c.save(), before)
        c.measure(Measurement(60, "gate", 0.4, True))
        self.assertEqual(c.inspect().time, 60)


if __name__ == "__main__":
    unittest.main()
