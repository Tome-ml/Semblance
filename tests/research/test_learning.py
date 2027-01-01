import json
import math
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from semblance import OutcomeLearner

ROOT = Path(__file__).resolve().parents[2]
EVALUATION = ROOT / "evaluation"
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from evaluation import datasets, metrics, validate
    from evaluation.studies import choices


class Learning(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "Only the offline evaluation uses NumPy")
    def test_replay_requires_the_same_protocol_and_refit(self):
        for name in ("results/continuity.json", "results/learning.json"):
            path = EVALUATION / name
            report = json.loads(path.read_bytes())
            studies = report.get("studies")
            weights, digest = validate.archived_fit(path, report, studies=studies)
            self.assertEqual(digest, report["fit_sha256"])
            self.assertNotIn("transfer", weights)
            self.assertNotIn("development", weights)
            for key in ("protocol_sha256", "dataset_sha256", "seed"):
                self.assertRaises(ValueError, validate.archived_fit, path, report | {key: None})
            with TemporaryDirectory() as tmp:
                bad = Path(tmp) / path.name
                bad.write_text(json.dumps(report | {"results_sha256": "0" * 64}))
                self.assertRaises(ValueError, validate.archived_fit, bad, report, studies=studies)
                if studies:
                    partial = dict(studies)
                    del partial["again"]
                    bad.write_text(
                        json.dumps(
                            report
                            | {
                                "studies": partial,
                                "fit_sha256": validate.fit_identity(partial),
                                "results_sha256": validate.identity(partial),
                            }
                        )
                    )
                    self.assertRaises(
                        ValueError, validate.archived_fit, bad, report, studies=studies
                    )
        self.assertRaises(ValueError, metrics.replay_weights, 1.0, True)
        fitted = {"a": 0.125, "b": 0.5}
        frozen = {"a": 0.125 + 1e-15, "b": 0.5}
        self.assertEqual(metrics.replay_weights(fitted, frozen), frozen)
        self.assertEqual(metrics.replay_weights(fitted, None), fitted)
        for bad in ({"b": 0.5, "a": 0.125}, {"a": 0.125}, {"a": 0.25, "b": 0.5}):
            self.assertRaises(ValueError, metrics.replay_weights, fitted, bad)

    def test_published_learning_sources_and_results(self):
        def read(name):
            return json.loads((EVALUATION / name).read_text(encoding="utf8"))

        manifest = read("provenance.json")
        spec = read("protocols/learning.json")
        self.assertEqual((spec["version"], spec["seed"]), ("transfer-1", 41703))
        for study, source in (manifest | spec["sources"]).items():
            if study == "openESM":
                continue
            self.assertTrue(source["title"] and source["files"])
            self.assertTrue(source["landing"].startswith("https://"))
            self.assertTrue(
                manifest["openESM"]["rights"] if study in validate.SURVEYS else source["license"]
            )
            for item in source["files"]:
                self.assertTrue(item["name"])
                self.assertGreater(item["bytes"], 0)
                self.assertRegex(item["sha256"], "^[a-f0-9]{64}$")
        report = read("results/learning.json")
        checksum = report.pop("results_sha256")
        self.assertEqual(checksum, validate.identity(report))
        self.assertEqual(report["source_sha256"], validate.source_hashes(learning=True))
        for script in EVALUATION.rglob("*.py"):
            self.assertIn(script.relative_to(ROOT).as_posix(), report["source_sha256"])
        self.assertEqual(report["protocol"], spec["version"])
        self.assertEqual(report["seed"], spec["seed"])
        self.assertEqual(
            report["protocol_sha256"], datasets.digest(EVALUATION / "protocols/learning.json")
        )
        self.assertEqual(
            report["dataset_sha256"],
            datasets.dataset_hashes(manifest, ["choices"])
            | datasets.dataset_hashes(spec["sources"], spec["sources"]),
        )
        self.assertEqual(report["fit_sha256"], validate.identity(report["fit"]))
        self.assertEqual(set(report["transfer"]["studies"]), set(spec["sources"]))
        for key in ("freeze_sha256", "folds_sha256"):
            self.assertRegex(report[key], "^[a-f0-9]{64}$")

    def test_runtime_parameters_match_the_archived_fit(self):
        from semblance.learning.outcomes import _PARAMETERS

        report = json.loads((EVALUATION / "results/learning.json").read_bytes())
        fit = report["fit"]
        self.assertEqual(validate.identity(fit), report["fit_sha256"])
        native = (ROOT / "native/src/outcomes.cpp").read_text(encoding="utf8")
        # Read the decimal initializer without exporting model internals in the SDK
        table = native.split("constexpr Parameters parameters[] =", 1)[1].split(";", 1)[0]
        rows = json.loads(table.replace("{", "[").replace("}", "]"))
        for i, name in enumerate(("no_decay", "enhanced")):
            retention = fit["retention"] if i else 1
            weights = tuple(fit["models"][name].values())
            self.assertEqual(_PARAMETERS[i], (retention, weights))
            self.assertEqual(rows[i], [retention, list(weights)])
        self.assertEqual(len(rows), len(_PARAMETERS))
        self.assertEqual(len(rows), 2)

    def test_choice_features_follow_the_protocol(self):
        from semblance.learning.outcomes import _PARAMETERS, _Context

        for rate, _ in _PARAMETERS:
            state = _Context()
            for token, (key, outcome) in enumerate(zip("abaaa", [1, 0, -0.5, 0.25, -0.75]), 1):
                state.record(key, outcome, token, rate)
            support = (rate + 1) * rate + 1
            self.assertEqual(
                state.features("a"),
                (
                    math.log1p(4),
                    1,
                    math.log(3),
                    3 / 6,
                    1,
                    math.log1p(2),
                    0,
                    0.75,
                    (rate * rate + 0.25) / (1 + support),
                    rate / (1 + support),
                    0.5 * rate / (1 + rate),
                    0.25,
                    0,
                ),
            )
            self.assertEqual(state.features("unknown"), (0,) * 13)

    @unittest.skipUnless(find_spec("numpy"), "Only the offline evaluation uses NumPy")
    def test_complete_transfer_evaluation(self):
        import scipy

        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from evaluation import learning
        report = json.loads((EVALUATION / "results/learning.json").read_bytes())
        env = report["environment"]
        legacy = json.loads((EVALUATION / "results/continuity.json").read_bytes())
        self.assertEqual(legacy["environment"]["numpy"], env["numpy"])
        for result in (legacy, report):
            self.assertEqual(result["environment"]["backend"], "python")
        self.assertEqual((env["numpy"], env["scipy"]), (learning.np.__version__, scipy.__version__))
        self.assertEqual((env["openblas_threads"], report["seed"]), ("1", learning.SEED))
        fit = report["fit"]
        index = learning.RATES.index(fit["retention"])
        discounted = learning.BASE + tuple(f"{name}{index}" for name in learning.PAST)
        self.assertEqual(tuple(fit["models"]["no_decay"]), learning.FEATURES)
        self.assertEqual(tuple(fit["models"]["enhanced"]), discounted)
        models = {
            *learning.SIMPLE,
            *learning.ABLATIONS,
            *learning.CANDIDATES,
            "shuffled",
            "shuffled_no_decay",
        }
        self.assertEqual(set(report["fit"]["models"]), models)
        transfer = report["transfer"]
        counts = {"bandit": (962, 135794), "partial": (230, 32660), "reversal": (49, 10290)}
        self.assertEqual(set(transfer["studies"]), set(counts))
        self.assertEqual(set(transfer["pooled"]["scientific_gate"]), set(learning.CANDIDATES))
        self.assertEqual(len(report["development"]["studies"]), 10)
        for name, task in {**transfer["studies"], "development": report["development"]}.items():
            self.assertEqual((task["people"], task["predictions"]), counts.get(name, (617, 65908)))
        for task in (report["development"], *transfer["studies"].values(), transfer["pooled"]):
            self.assertEqual(set(task["models"]), models)
            for scores in task["models"].values():
                self.assertEqual(set(scores), set(learning.METRICS))
                self.assertTrue(0 <= scores["accuracy"] <= 1)

    @unittest.skipUnless(find_spec("numpy"), "Only the offline evaluation uses NumPy")
    def test_outcome_prefixes_match_runtime_and_reset(self):
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from evaluation import learning
        trials = [(i % 3, v, v, 0) for i, v in enumerate([1, -1, None, 0, 1, -1, 0.5, 0])]
        with self.assertRaisesRegex(ValueError, "across studies"):
            list(learning.check_overlap([("fit", "a", trials), ("test", "b", trials)], {}))
        changed = trials[:-1] + [(0, -1, -1, 4)]
        self.assertEqual(
            list(learning.prefixes(trials, 3, 5)), list(learning.prefixes(changed, 3, 5))
        )
        x, y, ids, people, _ = learning.design([("s", "a", trials), ("s", "b", trials)], 3)
        self.assertEqual(len(people), 2)
        self.assertEqual(len(y), 14)
        fitted = json.loads((EVALUATION / "results/learning.json").read_text(encoding="utf8"))[
            "fit"
        ]
        for name, decay in (("enhanced", True), ("no_decay", False)):
            p = learning.probabilities(x, name, fitted["models"][name])
            self.assertTrue((p[ids == 0] == p[ids == 1]).all())
            model = OutcomeLearner(tuple("012"), decay=decay)
            for row, (choice, value, _, _) in zip(p[ids == 0], trials[:-1], strict=True):
                model.record(str(choice), value)
                for a, b in zip(row, model.predict().probabilities.values(), strict=True):
                    self.assertAlmostEqual(a, b, places=12)

    def test_choices_only_use_completed_trials(self):
        trials = [(0, 100), (1, -200), (1, 100), (2, 0)]
        base = list(choices.forecasts(trials, 9))
        self.assertEqual(len(base), len(trials) - 1)
        self.assertEqual(base, list(choices.forecasts(trials[:-1] + [(3, -800)], 9)))
        changed = list(choices.forecasts([trials[0], (1, 200), *trials[2:]], 9))
        self.assertEqual(base[0], changed[0])
        self.assertLess(base[1]["outcomes"][1], changed[1]["outcomes"][1])
        for name in ("no_recall", "familiarity", "frequency", "last"):
            self.assertEqual(base[1][name], changed[1][name])
        self.assertEqual(choices.credit(base[0]["no_recall"], 0), 0.25)
        self.assertEqual(choices.credit([0, 1, 0, 1], 1), 0.5)
        self.assertEqual(choices.credit([0, 1, 0, 1], 2), 0.0)
