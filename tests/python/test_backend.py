import math
import os
import pickle
import subprocess
import sys
import unittest
from copy import copy, deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import semblance
from semblance import (
    Character,
    Expectation,
    Experience,
    Goal,
    Measurement,
    OutcomeLearner,
    PreferenceLearner,
    Profile,
    SocialSignal,
)


class Backend(unittest.TestCase):
    def test_independent_learning_in_fresh_process(self):
        root = Path(semblance.__file__).resolve().parent.parent
        script = f"""
import os
import sys
sys.path.insert(0, {str(root)!r})
import semblance
assert set(semblance.__all__) <= set(dir(semblance))
assert "semblance.character" not in sys.modules
os.environ["SEMBLANCE_BACKEND"] = "invalid-after-selection"
from semblance import OutcomeLearner, backend

assert backend == {semblance.backend!r}
assert OutcomeLearner is semblance.OutcomeLearner
assert OutcomeLearner.restore.__doc__
model = OutcomeLearner(["slow", "fast"])
assert model.predict().probabilities == {{"slow": 0.5, "fast": 0.5}}
token = model.record("fast")
model = OutcomeLearner.restore(model.save())
model.resolve(token, -0.25)
assert model.predict().feedback == -0.25
assert "semblance.learning.preferences" not in sys.modules
from semblance import PreferenceLearner
assert PreferenceLearner(tuple("ab")).observe("one", "", "a").observations == 0
from semblance import evaluate_actions
assert evaluate_actions([("fast", 1), ("slow", 2)], learner=model).best == "slow"
assert "semblance.agent" not in sys.modules and "semblance._native_agent" not in sys.modules
from semblance import Agent, Observation
agent = Agent(learner=model)
agent.observe(Observation("sample"))
assert Agent.restore(agent.save()).learner.predict() == model.predict()
for name in ("character", "memory", "personality", "emotion", "social", "physiology"):
    assert "semblance." + name not in sys.modules, name
from semblance import Character, Experience
assert Character("one").respond(Experience(0, "cue", 0, 0)).emotion.arousal == 0
assert Character.restore.__doc__
assert (Character.__module__ == "semblance._native") == (backend == "native")
assert (Agent.__module__ == "semblance._native_agent") == (backend == "native")
assert semblance.ActionScore.__module__ == "semblance.decisions"
assert not hasattr(semblance, "unknown_export")
from semblance import *
for name in semblance.__all__:
    assert globals()[name] is getattr(semblance, name) is vars(semblance)[name]
"""
        subprocess.run([sys.executable, "-I", "-c", script], check=True)

    def test_backend_selection_in_fresh_process(self):
        root = Path(semblance.__file__).resolve().parent.parent
        with TemporaryDirectory() as folder:
            script = (
                f"import sys; sys.path[:0] = [{folder!r}, {str(root)!r}]; "
                "import semblance; print(semblance.backend)"
            )

            def check(mode, error=None):
                result = subprocess.run(
                    [sys.executable, "-I", "-c", script],
                    env=dict(os.environ, SEMBLANCE_BACKEND=mode),
                    capture_output=True,
                    text=True,
                )
                if error:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), "python")

            missing = "import sys; sys.modules['_semblance_native'] = None; "
            original = script
            script = missing + original
            check("auto")
            check("native", "Native Semblance is unavailable")
            check("unknown", "SEMBLANCE_BACKEND")
            script = original
            extension = Path(folder, "_semblance_native.py")
            extension.write_text('version = "0.0"')
            check("native", "Incompatible Semblance")
            check("auto", "Incompatible Semblance")
            if semblance.backend == "native":
                import _semblance_native

                extension.write_text(f"version = {_semblance_native.version!r}")
                check("native", "Incompatible Semblance")
                check("auto", "Incompatible Semblance")
            extension.write_text('raise RuntimeError("initialization failed")')
            check("python")
            check("auto", "initialization failed")
            extension.write_text("import missing_extension_dependency")
            for mode in ("auto", "native"):
                check(mode, "missing_extension_dependency")

    def test_agent_pickle_loads_without_the_extension(self):
        model = OutcomeLearner(["slow", "fast"])
        token = model.record("fast")
        agent = semblance.Agent(learner=model)
        agent.observe(semblance.Observation("sample", position=3))
        root = Path(semblance.__file__).resolve().parent.parent
        script = f"""
import pickle
import sys
sys.path.insert(0, {str(root)!r})
sys.modules["_semblance_native"] = None
from semblance import Agent, OutcomeLearner

restored = pickle.loads({pickle.dumps(agent)!r})
assert type(restored) is Agent and type(restored.learner) is OutcomeLearner
assert restored.save() == {agent.save()!r}
# The 0.10 reducer stored the bound restore method on the native class.
from semblance._native_agent import Agent as LegacyAgent
assert LegacyAgent.restore(restored.save()).save() == restored.save()
learner = restored.learner
del restored
learner.resolve({token}, 0.75)
assert learner.predict().feedback == 0.75
assert "semblance.character" not in sys.modules
"""
        subprocess.run(
            [sys.executable, "-I", "-c", script],
            env=dict(os.environ, SEMBLANCE_BACKEND="python"),
            check=True,
        )

    def test_replay_uses_restored_configuration(self):
        options = dict(
            learning=True,
            memory_limit=1,
            recall_outcomes=False,
            adaptation=True,
            physiology=Profile(),
        )
        actor = Character("guard", **options)
        actor.respond(Experience(10, "bell", 0, 0))
        restored = Character.restore(actor.save())
        restored.restore_goals('["SG01",[["watch",1,1,0,true],["ask",1,1,0,true]]]')
        self.assertEqual(restored.goals, (Goal("ask"), Goal("watch")))
        before = restored.save()
        events = [
            Experience(i, label, 0, 0.2, True, danger=0.5, adaptation_id=i)
            for i, label in enumerate(("bell", "ship", "bell"), 1)
        ]
        fresh = Character("guard", **options)
        expected = [fresh.respond(event) for event in events]
        self.assertEqual(restored.replay(iter(events), decisions=True), expected)
        self.assertEqual(restored.save(), before)

    def test_empty_import_and_corrected_flags(self):
        actor = Character("guard", learning=2)
        actor.learning = True
        actor.respond(Experience(1, "gate", 0, 0))
        before = actor.save()
        actor.restore_adaptation(Character("other").save_adaptation())
        self.assertEqual(actor.save(), before)
        self.assertRaises(ValueError, actor.update_goal, "unknown", invalid=1)
        actor.set_goal(Goal("known"))
        self.assertRaises(TypeError, actor.update_goal, "known", invalid=1)

    def test_physiology_copy_is_detached(self):
        actor = Character("guard", physiology=Profile())
        sample = Measurement(1, "gate", 0.3, True)
        actor.measure(sample)
        body = deepcopy(actor.physiology)
        self.assertEqual(body.snapshot(), actor.physiology.snapshot())
        self.assertEqual(body.pending, sample)
        self.assertEqual(body.last_sample, actor.physiology.last_sample)
        self.assertEqual(body.previous, {"gate": sample})
        body.reset()
        self.assertEqual(actor.physiology.previous, {"gate": sample})
        self.assertEqual(actor.physiology.pending, sample)
        actor.advance(2, demand=0.7, exertion=0.5)
        detached = pickle.loads(pickle.dumps(actor.physiology))
        self.assertEqual(detached.snapshot(), actor.physiology.snapshot())
        self.assertIsInstance(detached, semblance.Physiology)
        self.assertFalse(hasattr(actor.physiology, "save"))
        if semblance.backend == "native":
            for owner, name, value in (
                (actor, "character_id", "other"),
                (actor.physiology, "acute", 0.4),
            ):
                self.assertRaises(AttributeError, setattr, owner, name, value)

    def test_copy_keeps_pending_feedback_private(self):
        model = OutcomeLearner(tuple("ab"), memory_limit=1)
        token = model.record("a")
        other = copy(model)
        other.resolve(token, 1)
        model.resolve(token, -1)
        self.assertEqual(other.predict().feedback, 1)
        self.assertEqual(model.predict().feedback, -1)
        for field, value in (("decay", True), ("memory_limit", 0), ("choices", ("b", "c"))):
            self.assertRaises(AttributeError, setattr, other, field, value)

    def test_preference_tables_belong_to_one_copy_and_one_pair_of_names(self):
        model = PreferenceLearner(tuple("ab"))
        model.observe("", "", "a")
        before = model.state("", "")
        copy(model).observe("", "", "b")
        self.assertRaises(ValueError, model.observe, False, "", "a")
        self.assertRaises(ValueError, model.restore, 0, "", before)
        self.assertRaises(ValueError, model.state, "", None)
        self.assertEqual(model.state("", ""), before)

    def test_owner_copy_and_independent_feedback(self):
        c = Character("owner", learning=True, physiology=Profile(), adaptation=True)
        c.receive(
            SocialSignal(1, "alert", "Ada", "owner", "alarm", 0.8), expectation=Expectation(1, 2)
        )
        self.assertEqual(c.latest.external_prior, Expectation(1, 2))
        c.observe(Experience(2, "bell", 0, 0.1, adaptation_id=1))
        m = OutcomeLearner(["wait", "pass"])
        token = m.record("pass")
        before = c.save(), m.save()
        for duplicate in (deepcopy, lambda x: pickle.loads(pickle.dumps(x))):
            other, learner = duplicate(c), duplicate(m)
            self.assertEqual((other.save(), learner.save()), before)
            other.resolve_adaptation(1, 3, True)
            learner.resolve(token, -0.75)
            self.assertEqual((c.save(), m.save()), before)
        view = c.physiology
        c.advance(4, demand=0.7)
        del c
        self.assertEqual(view.time, 4)
        self.assertTrue(math.isfinite(view.activation))


if __name__ == "__main__":
    unittest.main()
