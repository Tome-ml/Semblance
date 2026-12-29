import pickle
import unittest

from semblance import (
    Action,
    ActionRequest,
    Character,
    Experience,
    Goal,
    Interaction,
    OutcomeLearner,
    Personality,
    evaluate_batch,
)


class Batch(unittest.TestCase):
    def test_historical_pickle_paths(self):
        from semblance import actions, decisions

        for record in (
            actions.Action,
            actions.ActionEvaluation,
            actions.ActionScore,
            actions.Goal,
            actions.GoalContribution,
            actions.SocialContribution,
            ActionRequest,
        ):
            module = "semblance" if record is ActionRequest else decisions.__name__
            name = record.__name__
            self.assertIs(pickle.loads(f"c{module}\n{name}\n.".encode()), record)
            self.assertEqual(record.__module__, module)
        actor = Character("Ada")
        decision = actor.respond(Experience(0, "bell", 0, 0))
        request = ActionRequest(actor, decision, (Action("wait"),))
        restored = pickle.loads(pickle.dumps(request))
        self.assertEqual(evaluate_batch([restored]), evaluate_batch([request]))

    def test_batch_preserves_owners_order_and_result_lifetimes(self):
        actors = [Character(str(i), learning=bool(i % 2), adaptation=True) for i in range(8)]
        shared = (Action("pass"), Action("wait", trust=0.3, other_id="Ada", goals={"safe": 0.5}))
        model = OutcomeLearner(["wait", "pass"])
        token = model.record("wait")
        jobs = []
        for i, actor in enumerate(actors):
            actor.set_goal(Goal("safe", progress=i / 8))
            actor.interact(Interaction(i, "promise", "Ada", reliability=i / 8))
            d = actor.respond(Experience(i, "bell", 0, 0.1, adaptation_id=1))
            options = (Action("pass", available=False),) if i == 0 else shared
            jobs.append(
                ActionRequest(
                    actor,
                    d,
                    options,
                    model if actor.learning else None,
                    influence=0.3 if actor.learning else 0,
                    explain=True,
                )
            )
        before = [c.save() for c in actors], model.save()
        expected = tuple(
            j.character.evaluate_actions(
                j.decision, j.actions, learner=j.learner, influence=j.influence, explain=True
            )
            for j in jobs
        )
        for _ in range(10):
            results = evaluate_batch(iter(jobs))
            self.assertEqual(results, expected)
            self.assertEqual(evaluate_batch(jobs, best_only=True), tuple(r.best for r in expected))
        self.assertEqual(evaluate_batch([]), ())
        self.assertRaises(TypeError, evaluate_batch, [None])
        self.assertRaises(
            ValueError, evaluate_batch, [*jobs, jobs[-1]._replace(actions=shared * 2)]
        )
        self.assertEqual(([c.save() for c in actors], model.save()), before)
        model.resolve(token, 0.5)
        for c in actors:
            c.forget_relationship("Ada")
            c.remove_goal("safe")
        del actors, jobs, model
        self.assertEqual(results, expected)
        self.assertEqual(pickle.loads(pickle.dumps(results)), expected)

    def test_falsey_learner_is_still_supplied(self):
        class EmptyLearner(OutcomeLearner):
            def __bool__(self):
                return False

        actor = Character("guard", learning=True)
        decision = actor.respond(Experience(0, "gate", 0, 0))
        actions = (Action("go"), Action("wait"))
        learner = EmptyLearner(("go", "wait"))
        request = ActionRequest(actor, decision, actions, learner, influence=0.5)
        result = actor.evaluate_actions(decision, actions, learner=learner, influence=0.5)
        self.assertEqual(result.scores[0].probability, 0.5)
        self.assertEqual(evaluate_batch([request]), (result,))

    def test_shared_actions_and_independent_characters(self):
        a = Character("Ada", Personality(caution=0.8), learning=True)
        b = Character("Eli", Personality(caution=0.1))
        a.set_goal(Goal("guard"))
        choices = (Action("wait"), Action("search", goals={"guard": 1}))
        learner = OutcomeLearner(["wait", "search"])
        jobs = [
            ActionRequest(b, b.respond(Experience(9, "bell", 0, 0.1)), choices),
            ActionRequest(a, a.respond(Experience(2, "door", 0, 0.2)), choices, learner),
            ActionRequest(a, a.respond(Experience(3, "bell", 0, 0)), choices[:1], learner),
        ]
        before = a.save(), b.save(), learner.save()
        scores = evaluate_batch(jobs)
        self.assertEqual([s.best for s in scores], ["wait", "search", "wait"])
        for job, score in zip(jobs, scores, strict=True):
            self.assertEqual(
                score,
                job.character.evaluate_actions(job.decision, job.actions, learner=job.learner),
            )
        self.assertRaisesRegex(
            ValueError, "Duplicate", b.evaluate_actions, jobs[0].decision, choices * 2
        )
        self.assertEqual((a.save(), b.save(), learner.save()), before)


if __name__ == "__main__":
    unittest.main()
