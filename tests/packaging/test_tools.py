import contextlib
import io
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class DeveloperTools(unittest.TestCase):
    def test_court_replay(self):
        demo = [sys.executable, ROOT / "examples/court.py"]
        replay = subprocess.check_output(demo, text=True)
        self.assertEqual(replay, subprocess.check_output(demo, text=True))
        self.assertRegex(replay, r"Alice +Unknown +\+0\.000 +support")
        self.assertRegex(replay, r"Robert +Unknown +\+0\.000 +support")
        self.assertRegex(replay, r"Alice +Broken +-0\.333 +defer +defer")
        self.assertRegex(replay, r"Alice +Kept +\+0\.000 +support +support")
        deferred = next(row for row in replay.splitlines() if "Broken" in row)
        *_, recalled, _, control = deferred.split()
        self.assertGreater(float(recalled), float(control))
        self.assertIn("witnessed 1, direct 0", replay)
        self.assertIn("Alice: defer", replay)
        self.assertIn("Robert: support", replay)
        self.assertIn("confidence -0.15, influence +0.60", replay)
        self.assertIn("Martin recommends defer during the tax audit", replay)
        self.assertIn("The game records support", replay)
        self.assertIn("Restored audit with 1 pending choice", replay)
        self.assertEqual(replay.count("during the tax audit"), 2)
        self.assertIn("risk 0.800", replay)
        self.assertIn("risk 0.780", replay)
        self.assertIn("learned contribution +0.123", replay)
        self.assertRegex(replay, r"Six routine calls +[\d.]+ +send clerk +attend")
        self.assertRegex(replay, r"Urgent summons +1\.000 +attend +attend")
        self.assertRegex(replay, r"Four more +[\d.]+ +attend +attend")
        self.assertRegex(replay, r"Unrelated cue +0\.500 +attend +attend")

    def test_court_votes_follow_requests(self):
        demo = [sys.executable, ROOT / "examples/court.py", "--play"]

        def play(vote):
            commands = (
                f"invalid\nrequest\nswitch\n{vote}\nrequest\nhonor\nswitch\n"
                "wait\ninspect\nquit\nrequest\n"
            )
            return subprocess.check_output(demo, input=commands, text=True)

        kept, broken = play("honor"), play("betray")
        self.assertEqual(kept.split("Promise kept.")[0], broken.split("Promise broken.")[0])
        self.assertIn("Type request", kept)
        self.assertIn("Vote first", kept)
        self.assertIn("60s  Alice  Martin recommends support", kept)
        self.assertIn("60s  Alice  Martin recommends defer", broken)
        self.assertIn("720s  Robert  trust +0.000", broken)
        self.assertEqual(broken.count("Martin recommends"), 2)

    def test_play_exits_cleanly_on_interrupt(self):
        def interrupted():
            raise KeyboardInterrupt
            yield

        for name in ("court", "harbor"):
            demo = str(ROOT / f"examples/{name}.py")
            with (
                self.subTest(name),
                patch.object(sys, "argv", [demo, "--play"]),
                patch.object(sys, "stdin", interrupted()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    runpy.run_path(demo, run_name="__main__")
                except KeyboardInterrupt:
                    self.fail("Ctrl+C escaped the example")

    def test_benchmark_runs_without_a_dataset(self):
        command = [sys.executable, ROOT / "benchmarks/benchmark.py", "--npcs", "2", "--ticks"]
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
        batch = subprocess.check_output([*command, "3", "--batch"], text=True)
        self.assertIn("16 candidates", batch)
        self.assertEqual(batch.count("individual"), 4)
        self.assertEqual(batch.count("names"), 4)
        runtime = subprocess.check_output([*command, "3", "--runtime", "8"], text=True)
        for operation in ("inspect", "save", "restore"):
            self.assertIn(operation, runtime)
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


if __name__ == "__main__":
    unittest.main()
