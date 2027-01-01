import json
import math
import unittest
from dataclasses import replace
from decimal import Decimal

from semblance import (
    Action,
    Character,
    Experience,
    Goal,
    GoalContribution,
    OutcomeLearner,
    Personality,
    Profile,
)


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
        model = OutcomeLearner(tuple("abc"), memory_limit=2)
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


if __name__ == "__main__":
    unittest.main()
