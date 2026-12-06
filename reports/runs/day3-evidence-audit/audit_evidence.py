"""Audit saved Day 3 evidence without importing or rerunning project code.

Only this audit directory receives files. Git operations are read-only.
Cleaning labels and saved per-episode scores are independently recounted;
this is not a new execution or an independent semantic judge.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN_ID = "20261206T123429164852+0800-day3"
COMMIT = "ec3250333565395d7c4a410ab786e709bcc01b1e"
RUN = ROOT / "reports/runs" / RUN_ID
DATA = RUN / "dataset"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def git(*arguments):
    return subprocess.check_output(["git", *arguments], cwd=ROOT)


def hashes(directory):
    return {p.relative_to(directory).as_posix(): sha(p.read_bytes())
            for p in sorted(directory.rglob("*")) if p.is_file()}


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "undefined_reason": None if denominator else "no_applicable_samples"}


def recalculate(evaluations):
    calls = sum(row["tool_calls"] for row in evaluations)
    valid = sum(row["schema_valid_calls"] for row in evaluations)
    checked = sum(row["provenance_checked_calls"] for row in evaluations)
    unfounded = sum(row["unfounded_calls"] for row in evaluations)
    milestones = [row["plan"] for row in evaluations
                  if row["difficulty"] == 3 and row["plan"]["required_steps"] > 0]
    return {"tasks": len(evaluations), "tool_schema_rate": ratio(valid, calls),
            "episode_success_rate": ratio(sum(row["l2_pass"] is True for row in evaluations), len(evaluations)),
            "plan_milestone_rate": ratio(sum(p["completed_steps"] for p in milestones), sum(p["required_steps"] for p in milestones)),
            "unfounded_argument_rate": ratio(unfounded, checked),
            "provenance_unscored_calls": calls - checked}


def main():
    destination, stdout_path = HERE / "audit_result.json", HERE / "audit.stdout.txt"
    if destination.exists() or stdout_path.exists():
        raise FileExistsError("Preserve existing audit evidence; choose a new audit directory.")
    result = {"schema_version": 1, "run_id": RUN_ID, "code_commit": COMMIT,
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "audit_script_sha256": sha(Path(__file__).read_bytes()),
              "command": [sys.executable, "-B", "reports/runs/day3-evidence-audit/audit_evidence.py"],
              "tool_versions": {"python": platform.python_version(), "os": platform.platform(),
                                "git": git("--version").decode().strip()},
              "checks": [], "limitations": [
                  "No replay, cleaner, evaluator, generator or test suite was imported or rerun.",
                  "Metric recomputation uses saved per-episode fields, not a fresh business execution.",
                  "Historical clean/unchanged flags are checked as recorded; source bytes are tied to commit A, not later working-tree documentation.",
                  "Controlled labels do not establish human-reviewed cleaning precision or model performance."]}

    def check(name, passed, **details):
        result["checks"].append({"name": name, "passed": bool(passed), **details})

    try:
        record, manifest, summary = read(RUN / "run.json"), read(RUN / "source_manifest.json"), read(DATA / "summary.json")
        input_files = [RUN / "run.json", RUN / "source_manifest.json"] + [p for p in DATA.iterdir() if p.is_file()]
        initial_hashes = {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in sorted(input_files)}
        result["evidence_input_sha256"] = initial_hashes
        check("formal_run_identity_and_flags", record["code_commit"] == COMMIT
              and record["working_tree_clean"] is True and record["source_snapshot_path"] is None
              and record["source_unchanged_during_run"] is True and record["status"] == "completed"
              and record["exit_code"] == 0 and record["model"] is None)

        tracked = set(git("ls-tree", "-r", "--name-only", "-z", COMMIT).decode("utf-8").split("\0")) - {""}
        expected_sources = {p for p in tracked if not p.startswith("reports/")}
        mismatches = [name for name, expected in manifest.items() if sha(git("show", f"{COMMIT}:{name}")) != expected]
        check("source_manifest_matches_git_blobs", not mismatches and set(manifest) == expected_sources,
              files_checked=len(manifest), mismatches=mismatches,
              missing_paths=sorted(expected_sources - set(manifest)), extra_paths=sorted(set(manifest) - expected_sources))
        source_hash_mismatches = [name for name, expected in summary["source_sha256"].items()
                                  if sha(git("show", f"{COMMIT}:{name}")) != expected]
        check("pipeline_source_hashes_match_commit", not source_hash_mismatches,
              files_checked=len(summary["source_sha256"]), mismatches=source_hash_mismatches)

        actual, rebuilt = hashes(DATA), hashes(ROOT / "data/processed" / RUN_ID / "rebuild")
        check("fourteen_artifacts_and_rebuild", len(actual) == 14 and actual == record["artifacts_sha256"]
              and actual == rebuilt and record["independent_rebuild_identical"] is True,
              files_checked=len(actual), differing_rebuild_paths=sorted(p for p in set(actual) | set(rebuilt) if actual.get(p) != rebuilt.get(p)))
        check("pipeline_and_rebuild_stdout", read(RUN / "pipeline.stdout.txt") == summary
              and read(RUN / "rebuild.stdout.txt") == summary)

        tasks = rows(DATA / "tasks.private.jsonl")
        mapping = {t["task_id"]: t for t in tasks}
        split_counts = Counter(t["split"] for t in tasks)
        owners = {}
        isolated = True
        for task in tasks:
            for field in ("scenario_family", "template_id", "group_id"):
                key = (field, task[field])
                if key in owners and owners[key] != task["split"]:
                    isolated = False
                owners[key] = task["split"]
        check("task_manifest_counts_hash_and_isolation", len(tasks) == len(mapping) == 36
              and split_counts == {"train": 12, "validation": 12, "test": 12} and isolated
              and canonical(tasks) == summary["tasks_canonical_sha256"], tasks=len(tasks), tasks_by_split=dict(split_counts))

        candidates, labels, decisions = (rows(DATA / name) for name in
            ("raw_candidates.jsonl", "control_manifest.jsonl", "decisions.jsonl"))
        candidate_map = {r["trajectory_id"]: r for r in candidates}
        label_map = {r["trajectory_id"]: r for r in labels}
        decision_map = {r["trajectory_id"]: r for r in decisions}
        check("cleaning_row_identity", len(candidates) == len(candidate_map) == len(labels) == len(label_map)
              == len(decisions) == len(decision_map) == 220 and set(candidate_map) == set(label_map) == set(decision_map))
        stage_counts = Counter(row["rejection_stage"] for row in decisions)
        funnel = {"input": len(decisions), "l1_pass": sum(r["l1_pass"] for r in decisions),
                  "l2_pass": sum(r["l2_pass"] for r in decisions), "accepted": sum(r["accepted"] for r in decisions),
                  "l1_rejected": stage_counts["L1"], "l2_rejected": stage_counts["L2"], "l3_duplicates": stage_counts["L3"]}
        check("cleaning_funnel_recount", funnel == summary["cleaning"]["funnel"]
              and (funnel["input"], funnel["accepted"], funnel["l1_rejected"], funnel["l2_rejected"], funnel["l3_duplicates"])
                  == (220, 36, 28, 120, 36)
              and funnel["input"] == sum(funnel[k] for k in ("accepted", "l1_rejected", "l2_rejected", "l3_duplicates")), counts=funnel)
        confusion = dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
        stage_mismatches, label_hash_mismatches = [], []
        for identifier, label in label_map.items():
            decision, candidate = decision_map[identifier], candidate_map[identifier]
            truth, predicted = label["should_accept"], decision["accepted"]
            if type(truth) is not bool or type(predicted) is not bool:
                raise ValueError("non-boolean controlled label")
            confusion["tp" if truth and predicted else "fn" if truth else "fp" if predicted else "tn"] += 1
            if label["expected_stage"] != decision["rejection_stage"]:
                stage_mismatches.append(identifier)
            if "candidate_sha256" in label and (canonical(candidate) != label["candidate_sha256"]
                    or canonical(candidate_map[label["parent_trajectory_id"]]) != label["parent_sha256"]):
                label_hash_mismatches.append(identifier)
        check("independent_control_confusion", confusion == {"tp": 36, "fp": 0, "fn": 0, "tn": 184}
              and all(summary["control_check"][key] == value for key, value in confusion.items())
              and not stage_mismatches and summary["control_check"]["stage_mismatches"] == [],
              confusion=confusion, stage_mismatches=stage_mismatches)
        check("control_parent_and_mutation_hashes", not label_hash_mismatches,
              files_or_rows_checked=sum("candidate_sha256" in label for label in labels), mismatches=label_hash_mismatches)
        accepted_file_ids = {r["trajectory_id"] for split in ("train", "validation", "test")
                             for r in rows(DATA / ("accepted_" + split + ".jsonl"))}
        check("accepted_files_match_decisions", accepted_file_ids == {r["trajectory_id"] for r in decisions if r["accepted"]})

        result["independently_recomputed_metrics"] = {}
        for strategy in ("reference", "no_retry"):
            evaluations = rows(DATA / (strategy + ".evaluation.jsonl"))
            trajectories = rows(DATA / (strategy + ".trajectories.jsonl"))
            check(strategy + "_one_attempt_per_task", Counter(r["task_id"] for r in evaluations) == Counter(mapping.keys())
                  and Counter(r["task_id"] for r in trajectories) == Counter(mapping.keys())
                  and {r["trajectory_id"] for r in evaluations} == {r["trajectory_id"] for r in trajectories})
            recomputed = {"overall": recalculate(evaluations), "by_split": {
                split: recalculate([r for r in evaluations if r["split"] == split]) for split in ("train", "validation", "test")}}
            saved = summary["evaluations"][strategy]
            mismatches = []
            for scope, values in [("overall", recomputed["overall"]), *recomputed["by_split"].items()]:
                target = saved["overall"] if scope == "overall" else saved["by_split"][scope]
                for key, value in values.items():
                    if target[key] != value:
                        mismatches.append(scope + "/" + key)
            check(strategy + "_independent_four_metric_recount", not mismatches, mismatches=mismatches)
            result["independently_recomputed_metrics"][strategy] = recomputed
        cli = read(RUN / "eval_cli/summary.json")
        cli_expected = dict(summary["evaluations"]["reference"])
        cli_expected["input_sha256"] = {"tasks": sha((DATA / "tasks.private.jsonl").read_bytes()),
                                         "candidates": sha((DATA / "reference.trajectories.jsonl").read_bytes())}
        check("separate_eval_cli_saved_results", cli == cli_expected and read(RUN / "eval_cli.stdout.txt") == cli
              and rows(RUN / "eval_cli/results.jsonl") == rows(DATA / "reference.evaluation.jsonl"))

        expected_steps = ["tests", "day2_regression_demo", "pipeline", "rebuild", "eval_cli", "scaffold"]
        steps = record["steps"]
        check("six_recorded_step_exit_codes", [s["name"] for s in steps] == expected_steps
              and all(s["exit_code"] == 0 and s["passed"] is True for s in steps),
              steps=[{"name": s["name"], "exit_code": s["exit_code"]} for s in steps])
        tests_text = (RUN / "tests.stderr.txt").read_text(encoding="utf-8")
        ok_count = len(re.findall(r"^test_.* \.\.\. ok$", tests_text, flags=re.MULTILINE))
        check("93_tests_in_real_stderr", re.findall(r"Ran (\d+) tests? in", tests_text) == ["93"]
              and ok_count == 93 and tests_text.rstrip().endswith("OK") and steps[0]["tests_run"] == 93,
              individually_logged_ok=ok_count)
        check("non_test_stderr_empty", all((RUN / s["stderr_path"]).stat().st_size == 0 for s in steps if s["name"] != "tests"),
              stderr_bytes={s["name"]: (RUN / s["stderr_path"]).stat().st_size for s in steps})
        demo, scaffold = read(RUN / "day2_regression_demo.stdout.txt"), read(RUN / "scaffold.stdout.txt")
        check("demo_and_scaffold_logs", demo["passed"] is True and len(demo["scenarios"]) == 4
              and scaffold["status"] == "passed" and scaffold["errors"] == [])
        check("audited_evidence_unchanged", initial_hashes == {
              p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in sorted(input_files)})
    except Exception as exc:
        result["audit_error"] = {"type": type(exc).__name__, "message": str(exc)}
    result["passed"] = bool(result["checks"]) and all(c["passed"] for c in result["checks"]) and "audit_error" not in result
    result["exit_code"] = 0 if result["passed"] else 1
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    output = json.dumps({"run_id": RUN_ID, "code_commit": COMMIT, "passed": result["passed"],
                         "checks": len(result["checks"]), "failed_checks": [c["name"] for c in result["checks"] if not c["passed"]],
                         "audit_error": result.get("audit_error"), "result": destination.relative_to(ROOT).as_posix(),
                         "result_sha256": sha(destination.read_bytes())}, ensure_ascii=False, indent=2) + "\n"
    with stdout_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(output)
    print(output, end="")
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
