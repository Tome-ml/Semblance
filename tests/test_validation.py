import hashlib
import io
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

from semblance import Experience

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
        invalid = subprocess.run([*command, "0"], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("must be positive", invalid.stderr)


class Continuity(unittest.TestCase):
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
        # Duplicating one person's identical session and blocks preserves their total weight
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
