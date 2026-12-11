"""Real command contracts for corpus creation and transcript evaluation."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Day3CLITests(unittest.TestCase):
    def invoke(self, script, *arguments, cwd=None):
        return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, arguments)],
                              cwd=cwd or ROOT, capture_output=True, timeout=30)

    def test_pipeline_runs_from_another_cwd_and_accounts_for_candidates(self):
        with TemporaryDirectory() as directory:
            p = self.invoke("run_day3.py", "--output", "output", "--variants-per-family", 1, cwd=directory)
            self.assertEqual(p.returncode, 0, p.stderr.decode())
            report = json.loads(p.stdout)
            self.assertEqual(report["tasks"], 9)
            self.assertEqual(report["control_check"]["stage_mismatches"], [])
            funnel = report["cleaning"]["funnel"]
            self.assertEqual(funnel["input"], sum(funnel[k] for k in ("accepted", "l1_rejected", "l2_rejected", "l3_duplicates")))
            output = Path(directory) / "output"
            self.assertEqual(len((output / "accepted_train.jsonl").read_text(encoding="utf-8").splitlines()), 3)
            public = (output / "tasks.public.jsonl").read_text(encoding="utf-8")
            for forbidden in ('"private"', '"goal"', '"faults"', '"fixture"'):
                self.assertNotIn(forbidden, public)

    def test_rebuild_has_identical_bytes(self):
        with TemporaryDirectory() as directory:
            one, two = Path(directory) / "one", Path(directory) / "two"
            for output in (one, two):
                result = self.invoke("run_day3.py", "--output", output, "--variants-per-family", 1)
                self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual({p.name: p.read_bytes() for p in one.iterdir()}, {p.name: p.read_bytes() for p in two.iterdir()})

    def test_existing_output_not_overwritten(self):
        with TemporaryDirectory() as directory:
            sentinel = Path(directory) / "keep.txt"
            sentinel.write_text("original")
            result = self.invoke("run_day3.py", "--output", directory)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(sentinel.read_text(), "original")
            self.assertEqual(list(Path(directory).iterdir()), [sentinel])

    def test_invalid_config_does_not_create_output(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            for value in (0, 101, -1):
                with self.subTest(value=value):
                    result = self.invoke("run_day3.py", "--output", output, "--variants-per-family", value)
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(output.exists())

    def test_evaluator_preserves_failed_tasks_in_successful_report(self):
        with TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            self.assertEqual(self.invoke("run_day3.py", "--output", data, "--variants-per-family", 1).returncode, 0)
            result = self.invoke("eval_agent.py", "--tasks", data / "tasks.private.jsonl",
                                 "--candidates", data / "no_retry.trajectories.jsonl", "--output", Path(directory) / "eval")
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            report = json.loads(result.stdout)
            metric = report["overall"]["episode_success_rate"]
            self.assertEqual((metric["numerator"], metric["denominator"]), (8, 9))

    def test_external_jsonl_rejects_duplicate_keys_without_success_artifact(self):
        with TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.jsonl"
            bad.write_text('{"task_id":"one","task_id":"two"}\n')
            output = Path(directory) / "eval"
            result = self.invoke("eval_agent.py", "--tasks", bad, "--candidates", bad, "--output", output)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
