import hashlib
import io
import json
import subprocess
import sys
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import Request

from semblance import Experience, OutcomeLearner

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "evaluation"
if (ROOT / "PKG-INFO").exists() and not EVALUATION.exists():
    raise unittest.SkipTest("Validation scripts are checkout-only")
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from evaluation import again, choices, controls, events, validate
    from evaluation.validate import Report


class DeveloperTools(unittest.TestCase):
    def test_checkpoint_replay_and_interactive_commands(self):
        demo = [sys.executable, ROOT / "examples/harbor.py"]
        replay = subprocess.check_output(demo, text=True)
        self.assertRegex(replay, r"20s +Ada +smuggle .*inspect +pass +1\b")
        self.assertRegex(replay, r"40s +Eli +honest +new .*pass +pass")
        self.assertRegex(replay, r"100s +Ada +honest .*pass +pass")
        self.assertIn("On watch: patrol", replay)
        self.assertIn("Gunfire: cover", replay)
        self.assertIn("All clear: patrol", replay)
        self.assertIn("Warehouse progress: 0.5 Experiences: 9", replay)
        self.assertEqual(replay.count("+0.600  allow"), 2)
        self.assertIn("-0.200  inspect", replay)
        self.assertIn("+0.333  inspect", replay)
        self.assertIn("witnessed 1  direct 0", replay)
        self.assertIn("Gunfire: cover Ada", replay)
        self.assertRegex(replay, r"Six false alarms .*continue +inspect")
        self.assertRegex(replay, r"Immediate danger +1[.]000 .*inspect +inspect")
        self.assertRegex(replay, r"Four more .*inspect +inspect")
        self.assertRegex(replay, r"Patrol +0[.]500 .*inspect +inspect")
        played = subprocess.check_output(
            [*demo, "--play"], input="smuggle\nwait\nhonest\nquit\nhonest\n", text=True
        )
        self.assertRegex(played, r"620s +Ada +honest .*pass +pass")
        self.assertNotIn("640s", played)

    def test_benchmark_runs_without_a_dataset(self):
        command = [sys.executable, ROOT / "scripts/benchmark.py", "--npcs", "2", "--ticks"]
        output = subprocess.check_output([*command, "3"], text=True)
        for operation in ("advance", "respond, recall off", "respond, recall on"):
            self.assertRegex(output, rf"{operation} +\d+\.\d+ +\d+\.\d+ +\d+\.\d+")
        self.assertIn("KiB", output)
        timing = subprocess.check_output([*command, "3", "--learning"], text=True)
        self.assertEqual(timing.count("predict + update"), 2)
        self.assertIn("retained bytes/NPC", timing)
        actions = subprocess.check_output([*command, "3", "--actions"], text=True)
        for size in (2, 4, 8, 16):
            for mode in ("off", "zero", "on", "restricted"):
                self.assertIn(f"{size} actions, prediction={mode}", actions)
        self.assertEqual(actions.count("evaluate + best"), 16)
        self.assertEqual(actions.count("evaluate + rank"), 16)
        goals = subprocess.check_output([*command, "3", "--goals"], text=True)
        self.assertEqual(goals.count("evaluate + best"), 10)
        self.assertEqual(goals.count("suspend + resume"), 4)
        self.assertIn("bytes/goal", goals)
        social = subprocess.check_output([*command, "3", "--relationships", "4"], text=True)
        self.assertIn("social + goal + learn", social)
        self.assertIn("bytes/relationship", social)
        adapted = subprocess.check_output([*command, "3", "--adaptation", "4"], text=True)
        self.assertIn("lookup + recovery", adapted)
        self.assertIn("resolve safe", adapted)
        invalid = subprocess.run([*command, "0"], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("must be positive", invalid.stderr)


class Continuity(unittest.TestCase):
    def check_full_studies(self, report):
        self.assertEqual(report["protocol"], "continuity-1")
        self.assertEqual(report["source_sha256"], validate.source_hashes())
        studies = report["studies"]
        self.assertEqual(set(studies), set(validate.STUDIES))
        for study in studies.values():
            self.assertEqual(study["status"], "RUN")
        game = studies["again"]
        self.assertEqual(game["partition"]["test"], dict(people=45, sessions=392, bins=15618))
        self.assertEqual(set(game["models"]), {"time", "activity", *again.STATES, *again.COMBINED})
        self.assertEqual(set(game["primary"]), again.PRIMARY)
        for row in game["models"].values():
            self.assertTrue({"rank", "direction", "calibrated_direction"} <= row.keys())
        task = studies["choices"]
        self.assertEqual((task["people"], task["choices"], len(task["studies"])), (617, 65908, 10))
        self.assertEqual(set(task["accuracy"]), set(next(choices.forecasts([(0, 1), (1, 0)], 9))))
        for name, counts in zip(
            validate.SURVEYS, [(74, 2224), (65, 7996), (46, 4816)], strict=True
        ):
            ar = studies[name]["held_out"]["AR"]
            self.assertEqual((ar["people"], ar["n"]), counts)
            self.assertGreaterEqual(ar["mae"], 0)

    def test_reject_stale_partial_and_smoke_reports(self):
        report = json.loads((EVALUATION / "results.json").read_bytes())
        with patch.dict(report["source_sha256"], {"evaluation/events.py": "0" * 64}):
            self.assertRaises(AssertionError, self.check_full_studies, report)
        with patch.dict(report["studies"]["again"], status="SMOKE"):
            self.assertRaises(AssertionError, self.check_full_studies, report)
        del report["studies"]["choices"]
        self.assertRaises(AssertionError, self.check_full_studies, report)

    @unittest.skipUnless(find_spec("numpy"), "Only the offline evaluation uses NumPy")
    def test_replay_requires_the_same_protocol_and_refit(self):
        for name in ("results.json", "learning_results.json"):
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
                bad = Path(tmp) / name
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
        self.assertRaises(ValueError, validate.replay_weights, 1.0, True)
        fitted = {"a": 0.125, "b": 0.5}
        frozen = {"a": 0.125 + 1e-15, "b": 0.5}
        self.assertEqual(validate.replay_weights(fitted, frozen), frozen)
        self.assertEqual(validate.replay_weights(fitted, None), fitted)
        for bad in ({"b": 0.5, "a": 0.125}, {"a": 0.125}, {"a": 0.25, "b": 0.5}):
            self.assertRaises(ValueError, validate.replay_weights, fitted, bad)

    def test_published_sources_parameters_and_results(self):
        def read(name):
            return json.loads((EVALUATION / name).read_text(encoding="utf8"))

        manifest = read("provenance.json")
        legacy = read("results.json")
        self.assertEqual(legacy["protocol_sha256"], validate.PROTOCOL)
        self.assertEqual(legacy["seed"], 41703)
        self.check_full_studies(legacy)
        self.assertEqual(
            legacy["dataset_sha256"], validate.dataset_hashes(manifest, validate.STUDIES)
        )
        self.assertEqual(legacy["fit_sha256"], validate.fit_identity(legacy["studies"]))
        self.assertEqual(legacy["results_sha256"], validate.identity(legacy["studies"]))
        spec = read("learning_protocol.json")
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
        report = read("learning_results.json")
        checksum = report.pop("results_sha256")
        self.assertEqual(checksum, validate.identity(report))
        self.assertEqual(report["source_sha256"], validate.source_hashes(learning=True))
        for script in EVALUATION.glob("*.py"):
            self.assertIn(script.relative_to(ROOT).as_posix(), report["source_sha256"])
        self.assertEqual(report["protocol"], spec["version"])
        self.assertEqual(report["seed"], spec["seed"])
        self.assertEqual(
            report["protocol_sha256"], validate.digest(EVALUATION / "learning_protocol.json")
        )
        self.assertEqual(
            report["dataset_sha256"],
            validate.dataset_hashes(manifest, ["choices"])
            | validate.dataset_hashes(spec["sources"], spec["sources"]),
        )
        self.assertEqual(report["fit_sha256"], validate.identity(report["fit"]))
        self.assertEqual(set(report["transfer"]["studies"]), set(spec["sources"]))
        for key in ("freeze_sha256", "folds_sha256"):
            self.assertRegex(report[key], "^[a-f0-9]{64}$")
        from semblance.learning.outcomes import _PARAMETERS

        for name, (rate, weights) in zip(("no_decay", "enhanced"), _PARAMETERS, strict=True):
            if name == "enhanced":
                self.assertEqual(rate, report["fit"]["retention"])
            for fitted, runtime in zip(
                report["fit"]["models"][name].values(), weights, strict=True
            ):
                self.assertAlmostEqual(fitted, runtime, delta=1e-7)

    @unittest.skipUnless(find_spec("numpy"), "Only the offline evaluation uses NumPy")
    def test_complete_transfer_evaluation(self):
        import scipy

        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from evaluation import learning
        report = json.loads((EVALUATION / "learning_results.json").read_bytes())
        env = report["environment"]
        legacy = json.loads((EVALUATION / "results.json").read_bytes())
        self.assertEqual(legacy["environment"]["numpy"], env["numpy"])
        self.assertEqual((env["numpy"], env["scipy"]), (learning.np.__version__, scipy.__version__))
        self.assertEqual((env["openblas_threads"], report["seed"]), ("1", learning.SEED))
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
        fitted = json.loads((EVALUATION / "learning_results.json").read_text(encoding="utf8"))[
            "fit"
        ]
        for name, decay in (("enhanced", True), ("no_decay", False)):
            p = learning.probabilities(x, name, fitted["models"][name])
            self.assertTrue((p[ids == 0] == p[ids == 1]).all())
            model = OutcomeLearner("012", decay=decay)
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

    def test_shuffle_preserves_exposure_timing_and_unknowns(self):
        history = [
            Experience(t, str(t % 2), 0, 0, consequence=x)
            for t, x in enumerate([-1, None, 1, 0, 0.5])
        ]

        def permute(seed):
            return list(controls.shuffled_history(history, Random(seed)).events)

        replay = permute(42)
        self.assertEqual(replay, permute(42))
        self.assertNotEqual(replay, history)
        self.assertCountEqual([e.consequence for e in replay], [e.consequence for e in history])
        self.assertIsNone(replay[1].consequence)
        for a, b in zip(history, replay, strict=True):
            self.assertEqual((a.time_seconds, a.memory_key), (b.time_seconds, b.memory_key))

    @unittest.skipUnless(find_spec("numpy"), "Only the offline evaluation uses NumPy")
    def test_calibrated_ties_and_class_balance(self):
        changes = {}
        for person, repeats in (("a", 1), ("b", 4)):
            for _ in range(repeats):
                controls.collect(changes, person, {"x": [0, 0.05, 1, 1, 0]}, [0, 0, 1, 1, 0])
        thresholds = controls.calibrate(changes)
        self.assertEqual(thresholds, {"x": 0.05, "constant": 0})
        report = controls.direction_report(changes, thresholds)
        self.assertAlmostEqual(report["x"]["raw"]["balanced_accuracy"], 5 / 6)
        self.assertAlmostEqual(report["x"]["calibrated"]["balanced_accuracy"], 1)
        self.assertAlmostEqual(report["constant"]["calibrated"]["balanced_accuracy"], 1 / 3)
        self.assertEqual(controls.signs([0, 0.05, 0, -1], 0.05), [0, 0, -1])
        self.assertEqual(len(changes["b"]["target"]), 16)

    def test_distinct_threats_and_matched_recall(self):
        shot = (0, 1, 0, 0.8, 0, 1, 0, 0, 0)
        aimed = (0, 0, 0, 0.8, 0, 0, 0, 1, 0)
        projectile = (0, 0, 0, 0.8, 0, 0, 0, 1, 1)
        samples = [shot, shot, aimed, projectile, shot]
        windows, _ = events.prepare(
            "fps", [(t * 3, 1, True, [s]) for t, s in enumerate(samples, 1)]
        )
        self.assertEqual(
            [w.rich.label for w in windows],
            ["gunfire", "gunfire", "targeted", "projectile", "gunfire"],
        )
        paths, apps = again.predict(windows)
        self.assertEqual(apps["outcomes"], apps["uniform"])
        self.assertEqual(paths["outcomes"][0], paths["uniform"][0])
        self.assertGreater(paths["outcomes"][1], paths["uniform"][1])
        self.assertEqual(apps["outcomes"][9].familiarity, 0)
        coefficients = {name: {"time": 1} for name in again.COMBINED}
        report = again.summarize(
            {("p", "fps", "1"): [(windows, [0, 1, 2, 3, 4])]}, coefficients, lambda *a, **kw: {}
        )
        first, repeat = (report["encounters"][k] for k in ("first", "repeat"))
        self.assertEqual((first["events"], first["rank_blocks"]), (3, 1))
        self.assertEqual((repeat["events"], repeat["rank_blocks"]), (2, 0))
        self.assertEqual(repeat["one_prior_harm"], 1)
        self.assertEqual(repeat["multiple_prior_harms"], 1)
        self.assertEqual(repeat["known_pairs"], 2)
        self.assertGreater(repeat["mean_surprise"], 0)

    @unittest.skipUnless(find_spec("numpy"), "Only the offline evaluation uses NumPy")
    def test_development_fit_weights_people_equally(self):
        sample = (0,) * len(events.SIGNALS["Shooter"])
        windows, _ = events.prepare(
            "fps", [(i * 3, x, True, [sample]) for i, x in enumerate([1, 0, 0.5, 0.2, 0], 1)]
        )
        first = [(windows, [0, 1, 2, 1, 0])]
        second = [(windows, [0, 1, 2, 3, 4])]
        train = {("p", "fps", "1"): first, ("q", "fps", "2"): second}
        reference = again.fit(train)
        paths, _ = again.predict(windows, reference)
        for name in reference:
            self.assertEqual(paths[name], again.forecast_one(windows, name, reference))
        self.assertIn("cue/activity", reference["telemetry"])
        self.assertIn("activity", reference["telemetry"])
        # Duplicating the same session and blocks for one person preserves their total weight
        train["p", "fps", "3"] = first * 3
        repeated = again.fit(train)
        self.assertEqual(reference.keys(), again.COMBINED.keys())
        for name, terms in reference.items():
            for feature, value in terms.items():
                self.assertAlmostEqual(repeated[name][feature], value, places=11)

    def test_context_edges_and_completed_events(self):
        # Sustained contact counts as a single crash even across windows
        crash = (0, 0.5, 1, 0, 0, 0)
        laps = (1, 0, 1, 0, 0, 0)
        rows = [(3, 1, True, [crash]), (6, 1, True, [crash]), (9, 1, True, [laps])]
        windows, counts = events.prepare("solid", rows)
        self.assertEqual((counts["crash"], counts["lap"]), (1, 1))
        self.assertEqual(windows[0].rich.consequence, -0.5)
        self.assertIsNone(windows[1].rich)
        self.assertIsNone(windows[1].onset)
        self.assertEqual(windows[2].rich.consequence, 1)
        self.assertIsNone(events.prepare("solid", rows[-1:])[0][0].rich.consequence)
        coarse = again.predict(windows)
        dense, _ = events.prepare("solid", [(*r[:3], r[3] * 50) for r in rows])
        self.assertEqual(coarse, again.predict(dense))
        paths, apps = coarse
        self.assertAlmostEqual(
            paths["onset"][0], paths["demand"][0] + 0.12 * (1 - paths["demand"][0])
        )
        self.assertEqual(apps["no_recall"][3], apps["outcomes"][3])
        self.assertEqual(apps["familiarity"][9].familiarity, apps["outcomes"][9].familiarity)
        self.assertEqual(apps["familiarity"][9].remembered_adversity, 0)
        self.assertGreater(apps["outcomes"][9].remembered_adversity, 0)

    def test_healing_needs_health_evidence(self):
        def healing(health):
            return (0, 0, 0, health, 0, 0, 1, 0, 0)

        rows = [(3 * i, 1, False, [healing(x)]) for i, x in enumerate([0, 0.3, 0.3, 0.4, 0.6], 1)]
        windows, counts = events.prepare("fps", rows)
        self.assertEqual(counts["recovery"], 1)
        self.assertIsNone(windows[0].rich.consequence)
        self.assertEqual([w.t for w in windows if w.rich], [3, 12])
        self.assertEqual(windows[3].rich.consequence, 0.5)

    def test_forecast_uses_only_current_and_prior_telemetry(self):
        key = ("p", "fps", "1")
        split = {"test": ["p"]}
        damage = (0, 1, 0, 0.5, 0, 1, 0, 0, 0)
        kill = (0, 0, 1, 0.5, 0, 1, 0, 0, 0)

        def replay(labels, last):
            samples = [damage, damage, last]
            block = [(3 * i, 1, True, y, [s]) for i, (s, y) in enumerate(zip(samples, labels), 1)]
            arms, _ = again.partition({key: [block]}, split)
            inputs, target = arms["test"][key][0]
            self.assertEqual(labels, target)
            coefficients = {
                "combined_outcomes": {"time": 1, "activity": 2, "outcomes": 3},
                "telemetry": {"time": 1, "activity": 1, "total_harm": 1, "net": 1},
            }
            paths, _ = again.predict(inputs, coefficients)
            for name in paths:
                self.assertEqual(paths[name], again.forecast_one(inputs, name, coefficients))
            return paths

        forecasts = replay([0, 0, 0], kill)
        self.assertEqual(forecasts, replay([20, -3, 4], kill))
        changed = replay([0, 0, 0], damage)
        for model in forecasts:
            self.assertEqual(forecasts[model][:2], changed[model][:2])
        self.assertNotEqual(forecasts["outcomes"][-1], changed["outcomes"][-1])
        self.assertRaises(ValueError, again.partition, {}, {"train": ["a"], "test": ["a"]})
        self.assertRaises(ValueError, again.partition, {}, {"test": ["p"]})

    def test_forecast_ties_and_direction(self):
        scores = again.score({"flat": [1, 1, 1], "same": [2, 2, 4]}, [-1, -1, 1])
        self.assertEqual(scores["flat"], 0)
        self.assertEqual(scores["flat_direction"], 0.5)
        self.assertEqual(scores["same"], 1)
        self.assertEqual(scores["same_direction"], 1)

    def test_frozen_protocol(self):
        protocol = (EVALUATION / "protocol.json").read_bytes()
        self.assertEqual(hashlib.sha256(protocol).hexdigest(), validate.PROTOCOL)

    def test_evaluation_paths(self):
        hashes = validate.source_hashes()
        for name in (
            "evaluation/validate.py",
            "evaluation/again.py",
            "evaluation/provenance.json",
            "src/semblance/character.py",
            "evaluation/events.py",
        ):
            self.assertEqual(hashes[name], hashlib.sha256((ROOT / name).read_bytes()).hexdigest())
        for path in (ROOT, ROOT / "src", EVALUATION / "cache"):
            self.assertRaisesRegex(ValueError, "outside", validate.external, path)

    def test_current_and_future_targets_cannot_enter_features(self):
        def histories(values):
            reports = [Report(1, i, y, (2 * y,)) for i, y in enumerate(values, 1)]
            return list(validate.sequential(reports, "grommisch", Counter()))

        first, second = histories([1, 2, 3, 4])
        changed = histories([1, 2, 50, 40])
        self.assertEqual(first, changed[0])
        self.assertNotEqual(second, changed[1])
        self.assertEqual(first.deviations, (1.0,))
        self.assertEqual(first.day, 1)

    def test_missing_and_overnight(self):
        reports = [
            Report(1, 1, 1),
            Report(1, 2, 2),
            Report(1, 4, 4),
            Report(2, 1, 1),
            Report(2, 2, None),
            Report(2, 3, 3),
            Report(2, 4, 4),
        ]
        reasons = Counter()
        [h] = validate.sequential(reports, "rowland", reasons)
        self.assertEqual(h.day, 2)
        self.assertEqual((h.n, h.last, reports[h.index].value), (5, 3, 4))
        self.assertEqual(reasons["day_boundary"], 1)
        self.assertEqual(reasons["counter_gap"], 1)
        self.assertEqual(reasons["missing_lag"], 1)

    def test_reproducible_person_split(self):
        people = [str(i) for i in range(30)]
        arms = validate.partition("again", people * 2)
        self.assertEqual(arms, validate.partition("again", reversed(people)))
        self.assertCountEqual(arms["train"] + arms["test"], people)

    def test_game_titles_and_recording_identity(self):
        header = "[control]player_id,[control]game,[control]session_id,[control]genre,[control]video_name"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "raw_annotation.csv"
            path.write_text(
                header + "\np,Heist!,s,Shooter,p_fps_s.webm\np,Heist!,s,Shooter,q_fps_s.webm\n"
            )
            rows = again.records(path, [], Counter())
            self.assertEqual(next(rows), (("p", "fps", "s"), []))
            self.assertRaisesRegex(ValueError, "Video identity", next, rows)

    def test_annotation_clock_and_padding(self):
        log = [(i / 4, i <= 3, i == 12, i, (0,)) for i in range(37)]
        trace = [(0, 0.0, 1), (1000, -2.0, 2), (4001, 1.0, 3), (12000, 2.0, 4), (12000, 0.0, 5)]
        counts = Counter()
        [block] = again.align(log, trace, counts)
        self.assertEqual(block[0], (3, 0.25, True, -2.0, ((0,),) * 12))
        self.assertEqual([b[3] for b in block], [-2.0, 1.0, 1.0])
        self.assertEqual((counts["terminal_ties"], counts["aligned_game_rows"]), (1, 36))
        self.assertEqual(again.align(log, trace[:2] + trace[1:], Counter()), [])
        self.assertEqual(again.align(log, trace[:-1], Counter()), [])

    def test_no_change_direction_is_averaged_by_person(self):
        def block(y):
            rows = [(i * 3, 0.2, False, [(0,) * 9]) for i in range(1, len(y) + 1)]
            return events.prepare("fps", rows)[0], y

        data = {
            ("a", "fps", "1"): [block([0, 1, 2]), block([0, 0, 1])],
            ("b", "fps", "2"): [block([0, 0, 0])],
        }
        coefficients = {name: {"time": 1} for name in again.COMBINED}
        summary = again.summarize(data, coefficients, lambda *a, **kw: {})
        self.assertEqual(summary["no_change_direction"], 0.625)
        self.assertTrue(again.PRIMARY.issubset(summary["paired"]))

    def test_gap_resets_pressure_activity_and_recall(self):
        sample = (0, 1, 0, 0.5, 0, 1, 0, 0, 0)
        log = [(t, t % 3 == 0, False, t, sample) for t in range(22) if not 9 < t <= 12]
        trace = [(0, 0.0, 1), (4000, 3.0, 2), (24000, 0.0, 3)]
        counts = Counter()
        blocks = again.align(log, trace, counts)
        self.assertEqual(counts["empty_windows"], 1)
        key = ("p", "fps", "1")
        arms, _ = again.partition({key: blocks}, {"test": ["p"]})
        first, second = arms["test"][key]
        paths, _ = again.predict(first[0])
        replay, appraisals = again.predict(second[0])
        self.assertEqual(paths["outcomes"], replay["outcomes"])
        self.assertEqual(replay["activity"][0], 1 / 3)
        self.assertEqual(appraisals["outcomes"][15].familiarity, 0)
        self.assertGreater(appraisals["outcomes"][18].familiarity, 0)

    def test_resume_requires_matching_bytes(self):
        expected = dict(bytes=4, sha256=hashlib.sha256(b"abcd").hexdigest())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "data.csv"
            part = path.with_suffix(".csv.part")
            for prefix in (b"xx", b"ab"):
                part.write_bytes(prefix)
                body = io.BytesIO(b"cd")
                body.status, body.headers = 206, {"Content-Range": "bytes 2-3/4"}
                request = Request("https://example.invalid/")
                with patch.object(validate, "urlopen", return_value=body):
                    if prefix == b"xx":
                        self.assertRaises(ValueError, validate.download, request, path, expected)
                        self.assertFalse(path.exists())
                    else:
                        validate.download(request, path, expected)
                        self.assertEqual(path.read_bytes(), b"abcd")
                self.assertEqual(request.get_header("Range"), "bytes=2-")
