import hashlib
import io
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import Request

from semblance import Character, Personality

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "evaluation"
if (ROOT / "PKG-INFO").exists() and not EVALUATION.exists():
    raise unittest.SkipTest("Validation scripts are checkout-only")
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    from evaluation import again, validate
    from evaluation.validate import Report


class Continuity(unittest.TestCase):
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
            "native/src/state.cpp",
            "tests/compare.py",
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

    def test_persistence_and_recall_are_separate(self):
        block = [(3, 0.1, True, 0), (6, 0.1, False, 1), (9, 0.1, True, 2)]
        first, second, third = [p for p, _, _ in again.forecasts(block)]
        self.assertEqual(first["A"], third["A"])
        self.assertGreater(second["B"], first["B"])
        self.assertEqual(second["C"], second["D"])
        self.assertLess(third["D"], third["C"])
        self.assertLess(third["pooled"], third["D"])
        self.assertEqual(third, list(again.forecasts(block[:2] + [(9, 0.1, True, -3)]))[-1][0])
        self.assertEqual(Character("new").personality.recovery_half_life_seconds, 60)
        self.assertFalse(Character("new", Personality()).learning)

    def test_annotation_clock_and_padding(self):
        log = [(i / 4, i <= 3, i == 12, False, i) for i in range(37)]
        trace = [(0, 0.0, 1), (1000, -2.0, 2), (4001, 1.0, 3), (12000, 2.0, 4), (12000, 0.0, 5)]
        counts = Counter()
        [block] = again.align(log, trace, counts)
        self.assertEqual(block[0], (3, 0.25, True, -2.0, 0.0))
        self.assertEqual([b[3] for b in block], [-2.0, 1.0, 1.0])
        self.assertEqual((counts["terminal_ties"], counts["aligned_game_rows"]), (1, 36))
        self.assertEqual(again.align(log, trace[:2] + trace[1:], Counter()), [])
        self.assertEqual(again.align(log, trace[:-1], Counter()), [])

    def test_impulse_mapping_and_carry_are_independent(self):
        block = [(3, 0.6, True, -1), (6, 0.6, True, 1), (9, 0.0, False, 0)]
        paths = again.trajectories(block, 0.25)
        self.assertEqual(paths, again.trajectories([(*r[:3], 100) for r in block], 0.25))
        self.assertEqual(paths["raw/add/D"][1], 1.0)
        self.assertLess(paths["isolated"][1], paths["isolated"][0])
        self.assertEqual(paths["rise/A"], [0.6, 0.0, 0.0])
        self.assertEqual(paths["scaled/A"], [0.15, 0.15, 0.0])
        retain = 0.5 ** (3 / 60)
        before = 0.6 * retain
        self.assertAlmostEqual(paths["raw/headroom/B"][1], before + (1 - before) * 0.6)
        self.assertAlmostEqual(paths["rise/add/B"][1], before)
        self.assertAlmostEqual(paths["matched_ewma"][0], 0.6 * (1 - retain))
        self.assertGreater(paths["sustained"][0], 0.0)
        for name in ("raw/add/D", "raw/headroom/D", "rise/add/D", "rise/headroom/D", "sustained"):
            self.assertAlmostEqual(paths[name][2], paths[name][1] * retain)

    def test_no_change_direction_is_averaged_by_person(self):
        def block(y):
            return [(i * 3, 0.2, False, v) for i, v in enumerate(y, 1)]

        data = {
            ("a", "fps", "1"): [block([0, 1, 2]), block([0, 0, 1])],
            ("b", "fps", "2"): [block([0, 0, 0])],
        }
        summary = again.saturation(data, 1.0, lambda *a, **kw: None, lambda *a: None)
        self.assertEqual(summary["no_change_direction"], 0.625)

    def test_time_projection_handles_ties(self):
        clock = again.ranks([3, 6, 9, 12])
        self.assertEqual(again.residual(clock, clock), [0.0] * 4)
        adjusted = again.residual(again.ranks([2, 1, 2, 3]), clock)
        self.assertAlmostEqual(again.correlation(adjusted, clock), 0.0)
        self.assertAlmostEqual(again.correlation(adjusted, adjusted), 1.0)

    def test_zero_rise_preserves_the_recall_opportunity(self):
        def final(visible):
            block = [(3, 0.1, True, 0), (6, 0.1, visible, 0), (9, 0.2, True, 0)]
            return list(again.forecasts(block, rise=True))[-1][0]

        same, changed = final(True), final(False)
        self.assertLess(same["D"], changed["D"])
        for arm in ("A", "B", "C", "pooled"):
            self.assertEqual(same[arm], changed[arm])

    def test_gap_resets_state_and_annotation_history(self):
        log = [(t, t % 3 == 0, False, False, t) for t in range(22) if not 9 < t <= 12]
        trace = [(0, 0.0, 1), (4000, 3.0, 2), (24000, 0.0, 3)]
        counts = Counter()
        first, second = again.align(log, trace, counts)
        self.assertEqual(counts["empty_windows"], 1)
        for block in (first, second):
            scores, repeated, _ = next(again.forecasts(block))
            self.assertFalse(repeated)
            self.assertIsNone(scores["previous"])
            self.assertEqual(scores["B"], 1 / 3)
            self.assertEqual(scores["C"], scores["D"])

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
