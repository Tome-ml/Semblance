import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
        self.assertIn("guard recommends inspect", replay)
        self.assertIn("Emergency medicine, game chose pass", replay)
        self.assertIn("Restored bell, trust in Ada 0.333", replay)
        self.assertIn("Bell at 6s, cue 0.4688", replay)
        played = subprocess.check_output(
            [*demo, "--play"], input="smuggle\nwait\nhonest\nquit\nhonest\n", text=True
        )
        self.assertRegex(played, r"620s +Ada +honest .*pass +pass")
        self.assertNotIn("640s", played)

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
