import math
import pickle
import sys
import unittest
from copy import copy, deepcopy
from struct import pack

from semblance import Agent, Character, Observation, OutcomeLearner, backend
from semblance._snapshot import _checksum
from semblance.agent import Agent as Reference


class Agents(unittest.TestCase):
    def test_empty_and_independent(self):
        agent = Agent()
        self.assertEqual(agent.inspect(), {})
        self.assertIsNone(agent.latest)
        self.assertIsNone(agent.position)
        self.assertIsNone(agent.learner)
        agent.update()
        self.assertRaises(ValueError, agent.set, "new", 1)
        self.assertRaises(ValueError, agent.get, "new")
        self.assertEqual(Agent.restore(agent.save()).save(), agent.save())
        self.assertEqual(Agent is Reference, backend == "python")
        if backend == "native":
            import _semblance_native

            self.assertIsInstance(agent._core, _semblance_native.Agent)

        initial = {"z": -500, "a": 2.25}
        first, second = Agent(initial), Agent(initial)
        initial.clear()
        first.set("z", 1e100)
        first.increment("a", -10)
        first.inspect().clear()
        self.assertEqual(list(first.inspect().items()), [("a", -7.75), ("z", 1e100)])
        self.assertEqual(second.get("z"), -500)
        self.assertEqual(second.save(), Agent({"a": 2.25, "z": -500}).save())

    def test_unicode_state_and_observations(self):
        name = "\U0001f30a" * 256
        agent = Agent({name: 0, "\u00e9": 1, "e\u0301": 2}, bounds={name: (0, 4)})
        agent.increment(name, 3)
        agent.observe(Observation(name, agent.inspect(), 0))
        restored = Agent.restore(agent.save())
        self.assertEqual(restored.recall(name)[0].values, {name: 3, "\u00e9": 1, "e\u0301": 2})
        self.assertEqual(restored.forget(name), 1)
        self.assertRaises(ValueError, restored.update, {name: 4, "\x00": 3})
        self.assertEqual(restored.get(name), 3)

    def test_invalid_definitions(self):
        for key in ("", " ", "\t", "x\0", "\u3000", "\udfff", 3):
            self.assertRaises(ValueError, Agent, {key: 0})
            self.assertRaises(ValueError, Observation, key)
            self.assertRaises(ValueError, Observation, "ok", {key: 1})
        for bad in (
            math.nan,
            math.inf,
            -math.inf,
            True,
            "1",
            2**53 + 1,
            -(2**53 + 1),
            2**63 - 1,
            10**400,
        ):
            self.assertRaises(ValueError, Agent, {"v": bad})
            self.assertRaises(ValueError, Observation, "sample", {"v": bad})
            self.assertRaises(ValueError, Observation, "sample", position=bad)
        duplicate = [("x", 1), ("x", 2)]
        self.assertRaises(ValueError, Agent, duplicate)
        self.assertRaises(ValueError, Observation, "ok", duplicate)
        for bounds in ({"z": (0, 1)}, {"v": (1, 0)}, {"v": (0, math.inf)}, {"v": (1, 2)}):
            self.assertRaises(ValueError, Agent, {"v": 0}, bounds=bounds)
        self.assertRaises(TypeError, Agent, learner=object())
        self.assertEqual(Agent({"x" * 64: 2**53}).get("x" * 64), 2**53)

        for exact in (2**53 + 2, -(2**63), 2**63):
            agent = Agent({"x": exact})
            agent.observe(Observation("clock", position=exact))
            restored = Agent.restore(agent.save())
            self.assertEqual(restored.get("x"), exact)
            self.assertEqual(restored.position, exact)
        for interval in (b"01", {0, 1}, {0: 1, 1: 2}):
            self.assertRaises(TypeError, Agent, {"x": 0}, bounds={"x": interval})

    def test_atomic_update(self):
        maximum = sys.float_info.max
        agent = Agent({"x": 0, "y": -2, "z": maximum}, bounds={"y": (-2, 2)})
        agent.update({"x": 4}, increments={"y": 4})
        self.assertEqual(agent.get("y"), 2)
        agent = Agent.restore(agent.save())
        before = agent.save()
        for changes in (
            {"assignments": [("x", -1), ("y", -3)]},
            {"assignments": [("x", 5), ("x", 4)]},
            {"assignments": {"x": 1}, "increments": {"x": 1}},
            {"assignments": {"x": -1}, "increments": {"unknown": 1}},
            {"increments": iter([("y", -1), ("x", 1), ("y", -1)])},
            {"increments": {"x": 1, "z": maximum}},
            {"increments": {"x": 1, "y": 0.1}},
            {"increments": {"x": 1, "z": math.nan}},
        ):
            with self.subTest(changes=changes):
                self.assertRaises(ValueError, agent.update, **changes)
                self.assertEqual(agent.save(), before)
        agent.update(increments={"x": 3, "y": -4})
        self.assertEqual(agent.inspect(), {"x": 7, "y": -2, "z": maximum})

    def test_observation_ownership_and_order(self):
        values = {"reward": 27, "balance": -5}
        event = Observation("trade", values, -1.5)
        values.clear()
        agent = Agent({"balance": 10}, learner=OutcomeLearner(["trade", "hold"]))
        agent.observe(event)
        self.assertEqual(list(agent.latest.values), ["balance", "reward"])
        self.assertEqual(agent.latest.values["balance"], -5)
        with self.assertRaises(TypeError):
            agent.latest.values["balance"] = 0
        self.assertEqual(agent.get("balance"), 10)
        self.assertEqual(agent.learner.predict().observations, 0)
        agent.observe(Observation("tick", position=-1.5))
        self.assertEqual(agent.latest.label, "tick")
        agent.observe(Observation("pause"))
        agent = Agent.restore(agent.save())
        self.assertEqual(agent.latest, Observation("pause"))
        self.assertEqual(agent.position, -1.5)
        self.assertRaises(TypeError, agent.observe, "event")
        self.assertRaises(ValueError, agent.observe, Observation("late", position=-2))
        self.assertEqual(agent.latest.label, "pause")
        agent.observe(Observation("resume", position=0))
        self.assertEqual(agent.position, 0)

    def test_bounded_recall_and_forgetting(self):
        for limit in (0, -1, False, 1.5, None, sys.maxsize + 1):
            self.assertRaises(ValueError, Agent, memory_limit=limit)
        agent = Agent(memory_limit=3, learner=OutcomeLearner(tuple("ab")))
        token = agent.learner.record("a", context="count")
        agent.observe(Observation("old"))
        first = Observation("count", {"delta": -9}, 2)
        gap = Observation("pause")
        last = Observation("count", {"delta": 7}, 4)
        for event in (first, gap, last):
            agent.observe(event)
        self.assertEqual(agent.recall(), (first, gap, last))
        self.assertEqual(agent.recall("count"), (first, last))
        with self.assertRaises(TypeError):
            agent.recall()[0].values["delta"] = 0
        self.assertEqual(agent.recall()[0].values["delta"], -9)
        self.assertEqual(agent.recall("old"), ())
        before = agent.save()
        self.assertRaises(ValueError, agent.observe, Observation("early", position=3))
        self.assertRaises(ValueError, agent.forget, "")
        self.assertEqual(agent.save(), before)
        resumed = Agent.restore(before)
        self.assertEqual(resumed.memory_limit, 3)
        self.assertEqual(resumed.forget("count"), 2)
        self.assertEqual(resumed.forget("count"), 0)
        self.assertEqual(resumed.latest, gap)
        self.assertEqual(agent.latest, last)
        resumed.learner.resolve(token, -1)
        self.assertEqual(resumed.learner.predict("count").feedback, -1)
        self.assertEqual(resumed.forget("pause"), 1)
        resumed = Agent.restore(resumed.save())
        self.assertEqual(resumed.recall(), ())
        self.assertIsNone(resumed.latest)
        self.assertEqual(resumed.position, 4)
        self.assertRaises(ValueError, resumed.observe, first)

    def test_default_history_preserves_legacy_layout_and_position(self):
        agent = Agent()
        agent.observe(Observation("x", position=2))
        agent.observe(Observation("y"))
        self.assertEqual(agent.recall(), (Observation("y"),))
        self.assertTrue(agent.save().startswith(b"AG01"))
        agent.forget("y")
        self.assertEqual(Agent.restore(agent.save()).position, 2)

    def test_feedback_survives_exchange_and_owner_lifetime(self):
        model = OutcomeLearner(["z", "a"], memory_limit=2, decay=True)
        token = model.record("z", context="β")
        agent = Agent(learner=model)
        agent.learner.record("a", 0.25, "a")
        agent.learner.record("a", -0.5, "β")
        self.assertEqual(model.predict("β").observations, 1)
        restored = Reference.restore(agent.save())
        self.assertEqual(restored.save(), agent.save())
        other = Agent.restore(restored.save())
        for owner in (agent, other, restored):
            owner.learner.resolve(token, 0.75)
            owner.learner.record("z", context="new")
            self.assertEqual(owner.learner.predict("a").observations, 0)
            self.assertEqual(owner.learner.predict("β").observations, 2)
        self.assertEqual(agent.save(), restored.save())
        self.assertEqual(agent.save(), other.save())
        self.assertEqual(model.pending_feedback(), ((token, "β", "z"),))
        view = pickle.loads(pickle.dumps(agent)).learner
        view.resolve(4, 1)
        self.assertEqual(view.predict("new").feedback, 1)
        self.assertIsNone(agent.learner.predict("new").feedback)

    def test_copies_own_transitions_and_pending_feedback(self):
        source = OutcomeLearner(["z", "a"], memory_limit=2, decay=True)
        source.record("z", -0.5, "z")
        source.record("a", 0.25, "a")
        old = source.record("z", context="z")
        latest = source.record("z", context="z")
        saved = source.save_bytes()
        agent = Agent({"x": 1}, bounds={"x": (0, 2)}, learner=source, memory_limit=2)
        event = Observation("first", {"x": 1}, 2)
        agent.observe(event)
        for duplicate in (copy, deepcopy):
            other = duplicate(agent)
            self.assertEqual(other.save(), agent.save())
            self.assertRaises(ValueError, other.increment, "x", 2)
            other.increment("x", 1)
            other.observe(Observation("second", position=3))
            other.observe(Observation("third"))
            self.assertEqual(agent.recall(), (event,))
            self.assertEqual(agent.get("x"), 1)
            self.assertEqual(agent.position, 2)
            for model in (duplicate(source), other.learner):
                self.assertEqual(model.save_bytes(), saved)
                self.assertRaises(ValueError, model.resolve, old, math.nan)
                model.resolve(latest, 1)
                model.resolve(old, -1)
                self.assertRaises(ValueError, model.resolve, old, 0)
                self.assertEqual(model.predict("z").feedback, 1)
                self.assertEqual(model.predict("z").evidence["z"], 1.95)
                self.assertEqual(model.record("a", context="new"), latest + 1)
                self.assertEqual(model.predict("a").observations, 0)
                model.record("z", 0.5, "z")
                self.assertEqual(source.save_bytes(), saved)
                self.assertEqual(agent.learner.save_bytes(), saved)
        agent.learner.resolve(old, 1)
        source.resolve(old, -1)
        self.assertNotEqual(agent.learner.predict("z").expected, source.predict("z").expected)

    def test_corrupt_snapshots(self):
        def sealed(payload):
            return payload + _checksum(payload)

        agent = Agent({"x": 1}, learner=OutcomeLearner(tuple("ab")))
        agent.learner.record("a")
        snapshot = agent.save()
        self.assertRaises(TypeError, Agent.restore, "AG01")
        self.assertRaises(ValueError, Character.restore, snapshot)
        entry = pack("<Qcd?", 1, b"x", 0, False)
        history = b"AG02" + pack("<QQ?d", 0, 2, True, 1)
        event = pack("<Qc?dQ", 1, b"x", True, 2, 0)
        for data in (
            Character("id").save(),
            snapshot[:-1],
            sealed(snapshot[:-8] + b"x"),
            sealed(b"AG02" + snapshot[4:-8]),
            sealed(b"AG01" + b"\xff" * 8),
            sealed(history + pack("<Q", 3) + event * 3 + b"\0"),
            sealed(history + pack("<Q", 1) + event + b"\0"),
            sealed(b"AG01" + pack("<Q", 2) + entry * 2 + bytes(2)),
            sealed(b"AG01" + bytes(8) + b"\x02\x00"),
            sealed(b"AG01" + bytes(9) + b"\x01" + sealed(b"SO01" + bytes(17) + b"\xff" * 8)),
        ):
            self.assertRaises(ValueError, Agent.restore, data)
        self.assertEqual(agent.save(), snapshot)
