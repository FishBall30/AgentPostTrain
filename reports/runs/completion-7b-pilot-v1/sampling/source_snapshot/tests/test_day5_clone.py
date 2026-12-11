"""Verifier contract checks; never clone, install packages, or run a model."""
from copy import deepcopy
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_day5_clone as verifier


class Day5CloneContractTests(unittest.TestCase):
    def test_only_the_exact_named_remote_can_be_used(self):
        for remote in ("https://github.com/FishBall30/AgentPostTrain.git",
                       "git@github.com:FishBall30/AgentPostTrain.git"):
            self.assertEqual(verifier.confirmed_remote(remote), remote)
        for remote in ("D:/local-repo", "https://github.com.evil.invalid/FishBall30/AgentPostTrain.git",
                       "https://token@github.com/FishBall30/AgentPostTrain.git",
                       "https://github.com/another/AgentPostTrain.git",
                       "https://github.com/FishBall30/AgentPostTrain.git?x=1", None):
            with self.subTest(remote=remote), self.assertRaises(ValueError):
                verifier.confirmed_remote(remote)

    def test_formal_scope_requires_actual_tests_and_clean_full_inference(self):
        names = ("tests", "day2_demo", "day3_regression", "day4_preparation",
                 "vllm_platform_preflight", "inference", "scaffold")
        formal = {"status": "completed", "exit_code": 0, "code_commit": "a" * 40,
                  "working_tree_clean": True, "source_unchanged_during_run": True,
                  "checks_only": False, "evaluation_split": "test", "limit": 0,
                  "model_inference_performed": True, "training_performed": False, "vllm_served": False,
                  "steps": [{"name": name, "exit_code": 3 if name == "vllm_platform_preflight" else 0,
                    "expected_exit": 3 if name == "vllm_platform_preflight" else 0,
                    "passed": True, **({"tests_run": 9} if name == "tests" else {})} for name in names]}
        self.assertEqual(verifier.validate_formal(formal, "a" * 40), 9)
        for field, value in (("working_tree_clean", False), ("source_unchanged_during_run", False),
                             ("checks_only", True), ("evaluation_split", "train"), ("limit", 3),
                             ("model_inference_performed", False), ("vllm_served", True)):
            candidate = deepcopy(formal); candidate[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verifier.validate_formal(candidate, "a" * 40)
        for count in (0, True):
            candidate = deepcopy(formal); candidate["steps"][0]["tests_run"] = count
            with self.subTest(count=count), self.assertRaises(ValueError):
                verifier.validate_formal(candidate, "a" * 40)
        candidate = deepcopy(formal); candidate["steps"][5]["exit_code"] = 124
        with self.assertRaises(ValueError):
            verifier.validate_formal(candidate, "a" * 40)

    def test_invalid_commit_and_existing_output_stop_before_any_git_or_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ca = root / "fixture-ca.crt"; ca.write_text("input validation fixture", encoding="utf-8")
            existing = root / "reports/runs/existing"; existing.mkdir(parents=True)
            marker = existing / "run.json"; marker.write_bytes(b"existing evidence")
            cases = [("short-sha", root / "reports/runs/new"), ("a" * 40, existing)]
            for commit, output in cases:
                argv = ["verify_day5_clone.py", "--code-commit", commit, "--output", str(output), "--ca-bundle", str(ca)]
                with self.subTest(commit=commit), patch.object(verifier, "ROOT", root), patch.object(sys, "argv", argv), \
                        patch.object(verifier, "git_at", side_effect=AssertionError("no Git permitted")) as git, \
                        redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    verifier.main()
                self.assertEqual(error.exception.code, 2)
                git.assert_not_called()
            self.assertEqual(marker.read_bytes(), b"existing evidence")
            self.assertFalse((root / "reports/runs/new").exists())


if __name__ == "__main__":
    unittest.main()
