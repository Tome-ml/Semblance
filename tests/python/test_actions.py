import inspect
import math
import pickle
import unittest
from copy import copy
from dataclasses import asdict, fields, replace
from decimal import Decimal

from semblance import (
    Action,
    ActionScore,
    Character,
    Experience,
    Interaction,
    OutcomeLearner,
    Personality,
    PreferenceLearner,
    Profile,
    evaluate_actions,
)


class HostUtilities(unittest.TestCase):
    def test_order_and_availability(self):
        result = evaluate_actions({"z": -3, "b": None, "a": -3, "c": -4})
        self.assertEqual(result.best, "z")
        self.assertEqual(result.excluded, ("b",))
        self.assertEqual([row.name for row in result.ranked], ["z", "a", "c"])
        self.assertIsNone(result.scores[0].probability)
        self.assertIsNone(evaluate_actions({}).best)
        self.assertEqual(evaluate_actions({"x": None}), (None, (), ("x",)))
        self.assertEqual(evaluate_actions([("free", 0), ("cost", -20)]).best, "free")

    def test_ties_after_learning_follow_the_host_order(self):
        model = OutcomeLearner(tuple("abc"))
        token = model.record("c")
        options = [("c", None), ("b", -2), ("a", -2)]
        result = evaluate_actions(iter(options), learner=model, influence=-1)
        self.assertEqual(result.best, "b")
        self.assertEqual([row.name for row in result.ranked], ["b", "a"])
        self.assertEqual([row.score for row in result.scores], [-2.5, -2.5])
        self.assertEqual(model.pending_feedback(), ((token, "", "c"),))

    def test_prediction_is_optional_and_separate_from_utility(self):
        model = OutcomeLearner(["short", "long", "custom"])
        for _ in range(12):
            model.record("short", 0.25, "round")
        before = model.save_bytes()
        options = {"long": 10, "custom": None, "short": 9.9}
        forecast = model.predict("round", ["long", "short"])
        neutral = evaluate_actions(options, learner=model, context="round")
        self.assertEqual(neutral.best, "long")
        self.assertEqual(neutral.scores[1].learned, 0)
        self.assertEqual(neutral.scores[1].probability, forecast.probabilities["short"])
        result = evaluate_actions(options, learner=model, context="round", influence=2)
        best, other = result.ranked
        self.assertEqual(result.best, "short")
        self.assertEqual(result.scores, (other, best))
        self.assertEqual(best.learned, 2 * forecast.probabilities["short"])
        self.assertEqual(best.score, 9.9 + best.learned)
        self.assertNotEqual(best.probability, forecast.expected["short"])
        self.assertEqual(evaluate_actions(options, learner=model, context="new").best, "long")
        self.assertEqual(model.save_bytes(), before)

    def test_invalid_actions_and_overflow(self):
        model = OutcomeLearner(tuple("ab"))
        model.record("a")
        before = model.save_bytes()
        self.assertRaises(TypeError, evaluate_actions, {("x", 1)})
        self.assertRaises(TypeError, evaluate_actions, {}, learner=object())
        self.assertRaises(ValueError, evaluate_actions, {}, influence=1)
        self.assertRaises(ValueError, evaluate_actions, {}, context=None)
        for actions in ([("x", 2), ("x", None)], {" ": None}, {"a\0": 0}, {"q": 1}):
            self.assertRaises(ValueError, evaluate_actions, actions, learner=model)
        for value in (True, math.inf, math.nan, 2**53 + 1):
            self.assertRaises(ValueError, evaluate_actions, {"a": value})
            self.assertRaises(
                ValueError, evaluate_actions, {"a": 0}, learner=model, influence=value
            )
        self.assertRaises(
            ValueError, evaluate_actions, {"a": 1e308}, learner=model, influence=1e308
        )
        result = evaluate_actions({"a": 10, "q": None}, learner=model, influence=-2)
        self.assertEqual(result.scores[0].score, 8)
        self.assertEqual(model.save_bytes(), before)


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
        self.assertEqual(tuple(inspect.signature(ActionScore).parameters), score.__match_args__)
        self.assertEqual(score.__getstate__(), (None, asdict(score)))
        self.assertEqual(pickle.loads(pickle.dumps(social)), social)
        # Protocol 2 NEWOBJ from 0.5 supplied positional fields without a BUILD step
        self.assertEqual(ActionScore.__new__(ActionScore, *tuple(score)), score)
        legacy = ActionScore.__new__(ActionScore)
        legacy.__setstate__((None, dict(zip(score.__match_args__[:13], score, strict=True))))
        self.assertEqual(legacy, score)
        self.assertRaises(AttributeError, legacy.__setstate__, social.__getstate__())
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

    def test_explanations_follow_each_target(self):
        guard = self.guard
        guard.interact(Interaction(2, "delivery", "merchant", reliability=1))
        before = guard.save()
        actions = (
            Action("ask", trust=1),
            Action("wait", available=False),
            Action("offer", other_id="visitor", trust=1),
            Action("trade", other_id="visitor", trust=-1),
            Action("accept", trust=1),
        )
        plain = guard.evaluate_actions(self.decision, iter(actions), other_id="merchant")
        detailed = guard.evaluate_actions(
            self.decision, iter(actions), other_id="merchant", explain=True
        )
        self.assertEqual((plain.best, detailed.best), ("ask", "ask"))
        self.assertEqual(plain.excluded, detailed.excluded)
        self.assertEqual(plain.scores, tuple(replace(s, social=None) for s in detailed.scores))
        for score, target in zip(
            detailed.scores, ("merchant", "visitor", "visitor", "merchant"), strict=True
        ):
            relationship = guard.relationship(target)
            self.assertEqual(score.social.relationship, relationship)
            self.assertEqual(score.score, relationship.trust)
        self.assertEqual(guard.save(), before)

    def test_explanation_and_explicit_learning(self):
        model = OutcomeLearner(tuple("abc"), memory_limit=2, decay=True)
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
        prior = model.predict("port", tuple("ab"))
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
            model = OutcomeLearner(tuple(names))
            for _ in range(3):
                model.record("c", 1.0)
            result = guard.evaluate_actions(d, options, learner=model, influence=0.3)
            self.assertEqual(result.scores[0].score, result.scores[1].score)
            self.assertEqual(result.best, "a")
            reverse = guard.evaluate_actions(d, reversed(options), learner=model, influence=0.3)
            self.assertEqual(reverse.scores, result.scores[::-1])
            self.assertEqual(reverse.best, "b")
            subset = tuple("bac")
            self.assertEqual(tuple(model.predict(available=subset).probabilities), subset)
            self.assertRaises(ValueError, model.predict, "", tuple("cc"))
            self.assertRaises(ValueError, model.predict, "", tuple("cx"))

    def test_changing_availability_preserves_feedback_and_eviction(self):
        guard, d = self.guard, self.decision
        model = OutcomeLearner(tuple("abc"), memory_limit=2)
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
        m = OutcomeLearner(tuple("ab"))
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
            TypeError, guard.evaluate_actions, d, [a], learner=PreferenceLearner(tuple("ab"))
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


if __name__ == "__main__":
    unittest.main()
