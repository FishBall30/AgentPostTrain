"""Exercise the real demonstration CLI in isolated working directories."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "demo_sandbox.py"
FIXTURE = PROJECT_ROOT / "data" / "samples" / "shop_state.json"


class DemoCliTests(unittest.TestCase):
    def run_demo(self, cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            check=False,
        )

    def test_default_fixture_runs_from_an_unrelated_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_demo(Path(directory))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["kind"], "scripted_synthetic_sandbox_demo")
        self.assertFalse(report["is_model_evaluation"])
        self.assertEqual(report["data_origin"], "synthetic")
        self.assertTrue(report["passed"])
        scenarios = {item["name"]: item for item in report["scenarios"]}
        self.assertEqual(
            set(scenarios),
            {
                "normal_six_tool_change",
                "scripted_clarification",
                "timeout_after_commit_idempotent_retry",
                "out_of_stock_rejection",
            },
        )
        for scenario in scenarios.values():
            self.assertTrue(scenario["passed"], scenario["expected_checks"])
            self.assertTrue(scenario["trace"])
            self.assertIn("input", scenario)
            self.assertTrue(all(check["passed"] for check in scenario["expected_checks"].values()))
        normal = scenarios["normal_six_tool_change"]
        self.assertEqual(len(normal["trace"]), 6)
        state = normal["final_state"]
        self.assertEqual(state["orders"]["ORD-001"]["sku"], "SKU-B")
        self.assertEqual(state["orders"]["ORD-001"]["quantity"], 2)
        self.assertEqual(state["orders"]["ORD-001"]["version"], 2)
        self.assertEqual(state["inventory"]["SKU-A"], 12)
        self.assertEqual(state["inventory"]["SKU-B"], 1)
        self.assertEqual(len(state["changes"]), 1)
        timeout = scenarios["timeout_after_commit_idempotent_retry"]
        self.assertEqual(len(timeout["final_state"]["changes"]), 1)
        self.assertEqual(timeout["final_state"]["inventory"]["SKU-B"], 1)
        self.assertEqual(
            timeout["expected_checks"]["first_call_unknown"]["actual"], "EXECUTION_UNKNOWN"
        )
        self.assertTrue(timeout["expected_checks"]["retry_is_idempotent_replay"]["actual"])
        clarification = scenarios["scripted_clarification"]
        self.assertEqual(
            clarification["expected_checks"]["missing_argument_error"]["actual"], "INVALID_ARGUMENT"
        )
        self.assertEqual(clarification["final_state"]["orders"]["ORD-001"]["version"], 1)

    def test_output_is_exclusively_created_and_cannot_be_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            target = cwd / "evidence.json"
            first = self.run_demo(cwd, "--fixture", str(FIXTURE), "--output", str(target))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, "")
            before = target.read_bytes()
            self.assertTrue(json.loads(before)["passed"])
            second = self.run_demo(cwd, "--output", str(target))
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("FileExistsError", second.stderr)
            self.assertEqual(target.read_bytes(), before)

    def test_missing_fixture_exits_nonzero_without_success_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            result = self.run_demo(cwd, "--fixture", str(cwd / "missing.json"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FileNotFoundError", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_malformed_fixture_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            fixture = cwd / "malformed.json"
            fixture.write_text("{not-json", encoding="utf-8")
            result = self.run_demo(cwd, "--fixture", str(fixture))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr)

    def test_unmet_expected_business_state_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            data = json.loads(FIXTURE.read_text(encoding="utf-8"))
            data["inventory"]["SKU-B"] = 1
            fixture = cwd / "insufficient-stock.json"
            fixture.write_text(json.dumps(data), encoding="utf-8")
            result = self.run_demo(cwd, "--fixture", str(fixture))
        self.assertNotEqual(result.returncode, 0)
        report = json.loads(result.stdout)
        self.assertFalse(report["passed"])
        self.assertTrue(any(not item["passed"] for item in report["scenarios"]))
        normal = next(item for item in report["scenarios"] if item["name"] == "normal_six_tool_change")
        self.assertFalse(normal["expected_checks"]["six_tool_calls_succeeded"]["passed"])


if __name__ == "__main__":
    unittest.main()
