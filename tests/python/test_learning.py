import json
import math
import unittest
from dataclasses import replace
from decimal import Decimal
from struct import pack

from semblance import (
    Action,
    Agent,
    Character,
    Experience,
    OutcomeLearner,
    Personality,
    PreferenceLearner,
    Profile,
    evaluate_actions,
)
from semblance._snapshot import _checksum


class OutcomeLearning(unittest.TestCase):
    def test_preference_retention_changes_before_update(self):
        model = PreferenceLearner(["a", "b"])
        model.observe("", "", "a")
        before = model.state("", "")
        for invalid in (True, -1, 2, math.nan, Decimal("0.5")):
            self.assertRaises(ValueError, setattr, model, "retention", invalid)
            self.assertEqual(model.retention, 1)
            self.assertEqual(model.state("", ""), before)
        self.assertRaises(AttributeError, setattr, model, "choices", ("a", "x"))
        model.retention = 0.5
        model.observe("", "", "b")
        self.assertEqual(model.state("", "")["weights"], {"a": 0.5, "b": 1})

    def test_forget_one_preference_table(self):
        model = PreferenceLearner(["a", "b"], retention=0.5)
        prior = model.predict("player", "north")
        model.observe("player", "north", "a")
        model.observe("player", "south", "b")
        model.observe("other", "north", "a")
        self.assertRaises(ValueError, model.forget, "player", None)
        self.assertTrue(model.forget("player", "north"))
        self.assertFalse(model.forget("player", "north"))
        self.assertEqual(model.predict("player", "south").probabilities["b"], 2 / 3)
        self.assertEqual(model.predict("other", "north").probabilities["a"], 2 / 3)
        self.assertEqual(model.observe("player", "north", "b"), prior)
        model.restore("player", "north", {"observations": 0, "weights": {"a": 0, "b": 0}})
        self.assertTrue(model.forget("player", "north"))

    def test_preference_pickle_keeps_existing_keys(self):
        model = PreferenceLearner.__new__(PreferenceLearner)
        model.__setstate__(
            {
                "choices": ("a", "b"),
                "retention": 0.5,
                "_counts": {(" ", "a\0"): (1, {"a": 1, "b": 0})},
            }
        )
        self.assertEqual(model.observe(" ", "a\0", "b").observations, 1)
        self.assertEqual(model.state(" ", "a\0")["weights"], {"a": 0.5, "b": 1})
        self.assertRaises(ValueError, model.observe, " ", "new", "b")
        self.assertTrue(model.forget(" ", "a\0"))
        self.assertRaises(ValueError, model.predict, " ", "a\0")

    def test_choice_collections_keep_explicit_order(self):
        options = {"b": 1, "a": 1}
        model = OutcomeLearner(options.keys())
        self.assertEqual(model.choices, ("b", "a"))
        self.assertEqual(
            tuple(model.predict(available=options.keys()).probabilities), model.choices
        )
        self.assertEqual(evaluate_actions(options.items()).best, "b")
        for cls in (OutcomeLearner, PreferenceLearner):
            self.assertEqual(cls(iter(["b", "a"])).choices, ("b", "a"))
            for invalid in ([], ["a"], ["a", "a"], ["a", None]):
                self.assertRaises(ValueError, cls, invalid)
        model = OutcomeLearner(["a", "b"])
        model.record("b")
        before = model.save_bytes()
        for invalid in ("move", b"ab", bytearray(b"ab"), {"a", "b"}, {"a": 1, "b": 2}):
            self.assertRaises(TypeError, OutcomeLearner, invalid)
            self.assertRaises(TypeError, PreferenceLearner, invalid)
            self.assertRaises(TypeError, model.predict, available=invalid)
        prediction = model.predict(available=iter(["b", "a"]))
        self.assertEqual(tuple(prediction.probabilities), ("b", "a"))
        self.assertEqual(model.save_bytes(), before)
        preferences = PreferenceLearner(["a", "b"])
        self.assertRaises(TypeError, preferences.replay, ["aba"])
        self.assertRaises(TypeError, preferences.replay, {("x", "", "a")})

    def test_action_names_and_learning_keys(self):
        choices = ("\u00e9", "e\u0301", "\U0001f6a2" * 128)
        model = OutcomeLearner(choices)
        context = "\u591c" * 100
        preferences = PreferenceLearner(choices)
        preferences.observe("", "", choices[0])
        self.assertEqual(preferences.predict("", "").observations, 1)
        tied = evaluate_actions(dict.fromkeys(choices, 1), learner=model, context=context)
        self.assertEqual(tied.best, choices[0])
        model.record(choices[2], context=context)
        before = model.save_bytes()
        for bad in (" ", "\u00a0\u3000", "x\0y", "\ud800", 1, None):
            self.assertRaises(ValueError, Action, bad)
            self.assertRaises(ValueError, evaluate_actions, [(bad, None)])
            self.assertRaises(ValueError, OutcomeLearner, ["a", bad])
            self.assertRaises(ValueError, PreferenceLearner, ["a", bad])
            self.assertRaises(ValueError, preferences.observe, "", bad, choices[0])
            self.assertRaises(ValueError, model.record, bad)
            self.assertRaises(ValueError, model.record, choices[0], context=bad)
            self.assertRaises(ValueError, model.forget, bad)
            self.assertRaises(ValueError, model.predict, bad)
            self.assertRaises(ValueError, evaluate_actions, {}, context=bad)
        self.assertEqual(model.save_bytes(), before)
        self.assertEqual(OutcomeLearner.restore(before).predict(context), model.predict(context))

    def test_legacy_choices_survive_text_and_binary_restore(self):
        saved = '["SO01",[" ","a\\u0000b"],32,false,0,[],[]]'
        model = OutcomeLearner.restore(saved)
        token = model.record(" ")
        fields = json.loads(model.save())
        fields[5][0][0] = fields[6][0][1][0] = " "
        restored = OutcomeLearner.restore(json.dumps(fields))
        agent = Agent.restore(Agent(learner=restored).save())
        agent.learner.resolve(token, 1)
        self.assertEqual(agent.learner.predict(" ").previous, " ")
        self.assertEqual(agent.learner.choices, (" ", "a\0b"))
        self.assertTrue(agent.learner.forget(" "))

    def test_unencodable_names_cannot_displace_pending_feedback(self):
        self.assertRaises(ValueError, OutcomeLearner, ["a", "\ud800"])
        model = OutcomeLearner(tuple("ab"), memory_limit=1)
        token = model.record("a", context="夜")
        before = model.save_bytes()
        self.assertRaises(ValueError, model.record, "b", context="\ud800")
        for enabled in (False, True):
            actor = Character("guard", learning=enabled)
            event = Experience(0, "a", 0, 0)
            self.assertRaises(TypeError, actor.respond_choice, event, None, influence=0)
            self.assertRaises(TypeError, actor.respond_choice, None, model, influence=0)
            self.assertEqual(actor.experience_count, 0)
        self.assertEqual(model.save_bytes(), before)
        model.resolve(token, 1)

    def test_forget_expires_only_matching_feedback_and_never_reuses_tokens(self):
        for decay in (False, True):
            model = OutcomeLearner(["fast", "slow"], decay=decay)
            first = model.record("fast", context="solo")
            other = model.record("fast", context="team")
            last = model.record("fast", context="solo")
            self.assertTrue(model.forget("team"))
            self.assertFalse(model.forget("team"))
            self.assertEqual(model.predict("team").observations, 0)
            self.assertEqual(model.predict("solo").observations, 2)
            binary = model.save_bytes()
            self.assertTrue(binary.startswith(b"SO02"))
            self.assertRaises(ValueError, OutcomeLearner.restore, binary[:-1])
            self.assertRaises(
                ValueError, OutcomeLearner.restore, model.save().replace("SO02", "SO01")
            )
            for data in (model.save(), binary):
                saved = OutcomeLearner.restore(data)
                self.assertEqual(saved.save_bytes(), binary)
                for token, value in ((other, 1), (last, math.nan), (first, 2), (999, 0)):
                    self.assertRaises(ValueError, saved.resolve, token, value)
                    self.assertEqual(saved.save_bytes(), binary)
                saved.resolve(last, 1)
                saved.resolve(first, -0.5)
                forecast = saved.predict("solo")
                self.assertEqual(forecast.feedback, 1)
                self.assertEqual(forecast.expected["fast"], -0.25)
                self.assertRaises(ValueError, saved.resolve, first, 1)
                self.assertTrue(saved.forget("solo"))
                fresh = OutcomeLearner.restore(saved.save_bytes())
                self.assertEqual(fresh.record("slow"), last + 1)
                self.assertRaises(ValueError, fresh.resolve, last, 1)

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
        m = OutcomeLearner(tuple("abc"), memory_limit=2)
        first = m.record("a", context="gate")
        second = m.record("b", context="port")
        guard = Character("guard", learning=True)
        event = Experience(0, "a", 0, 0, location="gate")
        snapshot = m.save()
        prior = m.predict("gate")
        for _ in range(3):
            self.assertEqual(m.predict("new", tuple("ab")).probabilities, {"a": 0.5, "b": 0.5})
            m.predict("gate", tuple("bc"))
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

    def test_single_available_choice_keeps_evidence_and_feedback(self):
        model = OutcomeLearner(tuple("ab"), decay=True)
        model.record("b", -0.5)
        token = model.record("b")
        model.resolve(token, 1)
        forecast = model.predict(available=["b"])
        self.assertEqual(forecast.probabilities, {"b": 1.0})
        self.assertEqual(forecast.evidence, {"b": 1.0})
        self.assertEqual(forecast.expected, {"b": -0.25})
        self.assertEqual(forecast.feedback, 1)
        self.assertRaises(ValueError, model.predict, available=["unknown"])

    def test_rejected_operations_preserve_both_states(self):
        m = OutcomeLearner(tuple("ab"), memory_limit=1)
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

    def test_binary_and_json_restore_keep_context_eviction_order(self):
        model = OutcomeLearner(["a", "b"], memory_limit=2)
        model.record("a", context="z")
        token = model.record("b", context="a")
        for data in (model.save_bytes(), model.save()):
            other = OutcomeLearner.restore(data)
            other.record("a", 1, "new")
            self.assertEqual(other.pending_feedback(), ((token, "a", "b"),))
            other.resolve(token, -1)
            self.assertEqual(other.predict("a").feedback, -1)
            self.assertEqual(other.predict("z").observations, 0)
        fields = json.loads(model.save())
        fields[5][1][0] = "z"
        self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(fields))
        raw = model.save_bytes()[:-8]
        # The same context name occurs in the history and in pending feedback
        bad = raw.replace(b"z", b"a")
        self.assertRaises(ValueError, OutcomeLearner.restore, bad + _checksum(bad))

    def test_pending_token_cannot_claim_another_choices_last_visit(self):
        model = OutcomeLearner(tuple("ab"))
        model.record("a")
        model.record("b", 1)
        model.record("a", 0)
        fields = json.loads(model.save())
        fields[-1][0][0] = 2
        self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(fields))
        binary = model.save_bytes()
        payload = binary[:-33] + pack("<Q", 2) + binary[-25:-8]
        self.assertRaises(ValueError, OutcomeLearner.restore, payload + _checksum(payload))

        # A different context shifts the global token without changing local visit numbers
        mixed = OutcomeLearner(tuple("ab"))
        mixed.record("a", 1, "other")
        token = mixed.record("a")
        mixed.record("b", 1)
        mixed.record("a", 0)
        for saved in (mixed.save(), mixed.save_bytes()):
            OutcomeLearner.restore(saved).resolve(token, 1)

    def test_last_departure_must_reach_a_later_visit(self):
        model = OutcomeLearner(tuple("abc"))
        for choice in "abc":
            model.record(choice, 0)
        fields = json.loads(model.save())
        traces = fields[5][0][1]["traces"]
        traces["a"]["when"], traces["b"]["when"] = 2, 1
        self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(fields))

    def test_snapshot_cannot_assign_feedback_before_the_choice(self):
        model = OutcomeLearner(tuple("ab"))
        model.record("a", 1)
        model.record("b")
        model.record("a", 0)
        saved = model.save()
        fields = json.loads(saved)
        fields[-1][0][0] = 1
        self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(fields))
        repeated = saved.replace('"n":3', '"n":0,"n":3')
        self.assertRaises(ValueError, OutcomeLearner.restore, repeated)
        binary = model.save_bytes()
        for payload in (
            binary[:-33] + pack("<Q", 1) + binary[-25:-8],
            binary[:4] + pack("<Q", 2**63) + binary[12:-8],
            binary[:-8].replace(b"a", b"\xff"),
        ):
            self.assertRaises(ValueError, OutcomeLearner.restore, payload + _checksum(payload))
        for data in (binary, saved.encode()):
            restored = OutcomeLearner.restore(data)
            restored.resolve(2, 1)
            self.assertEqual(restored.predict().expected["b"], 0.5)

    def test_invalid_snapshot_cannot_reopen_completed_feedback(self):
        for decay in (False, True):
            m = OutcomeLearner(tuple("ab"), decay=decay)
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

    def test_unreachable_choice_histories(self):
        for decay in (False, True):
            model = OutcomeLearner(tuple("ab"), decay=decay)
            model.record("a", 1)
            model.record("a", 0.5)
            saved = model.save()
            for change in ("run", "losses", "latest", "clock"):
                data = json.loads(saved)
                state = data[5][0][1]
                if change == "run":
                    state["run"] = 1
                elif change == "clock":
                    data[4] = state["token"] = 4
                else:
                    state["traces"]["a"][change] = int(change == "losses")
                with self.subTest(decay=decay, change=change):
                    self.assertRaises(ValueError, OutcomeLearner.restore, json.dumps(data))
            self.assertEqual(OutcomeLearner.restore(saved).predict(), model.predict())

    def test_discounted_support_at_saturation_and_count_limit(self):
        m = OutcomeLearner(tuple("ab"), decay=True)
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
            m = OutcomeLearner(tuple("ab"), memory_limit=2, decay=decay)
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
        m = OutcomeLearner(tuple("abc"))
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
        self.assertEqual(m.predict(available=["c"]).probabilities, {"c": 1})

    def test_replay_reversal_and_bounds(self):
        for decay in (True, False):
            m = OutcomeLearner(tuple("abcde"), memory_limit=2, decay=decay)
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


if __name__ == "__main__":
    unittest.main()
