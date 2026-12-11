"""Capture real Day 3 checks and deterministic rebuilds against a source commit."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

from record_run import ROOT, ZONE, git, now, sources


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def hashes(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 600:
        parser.error("timeout must be in [1, 600]")
    dirty = bool(git("status", "--porcelain=v1", "--untracked-files=all"))
    if dirty and not args.allow_dirty:
        print("Commit source first, or explicitly use --allow-dirty for a development snapshot.", file=sys.stderr)
        return 2
    inputs = sources()
    run_id = datetime.now(ZONE).strftime("%Y%m%dT%H%M%S%f+0800-day3")
    folder = ROOT / "reports/runs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "source_manifest.json", {name: hashlib.sha256(value).hexdigest() for name, value in inputs.items()})
    if dirty:
        for name, content in inputs.items():
            target = folder / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    record = {"schema_version": 1, "is_template": False, "run_id": run_id, "status": "running", "started_at": now(),
              "code_commit": git("rev-parse", "HEAD"), "working_tree_clean": not dirty,
              "source_manifest_path": "source_manifest.json", "source_snapshot_path": "source_snapshot" if dirty else None,
              "environment": {"python": platform.python_version(), "os": platform.platform(), "git": git("--version"), "dependencies": "standard library only"},
              "seed": 20261206, "random_draws": False, "model": None, "steps": [],
              "limitations": ["Scripted synthetic development checks, not LLM generation or model benchmark.", "No BGE, judge, model training, GPU inference or API calls."]}
    write(folder / "run.json", record)

    def execute(name, arguments):
        step = {"name": name, "command": [sys.executable, *arguments], "started_at": now(),
                "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
        with (folder / step["stdout_path"]).open("xb") as out, (folder / step["stderr_path"]).open("xb") as err:
            try:
                step["exit_code"] = subprocess.run(step["command"], cwd=ROOT, stdout=out, stderr=err, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step["exit_code"] = 124
                err.write(b"\nrecord_day3: configured step timeout exceeded.\n")
        step["finished_at"], step["passed"] = now(), step["exit_code"] == 0
        if name == "tests":
            found = re.search(r"Ran (\d+) tests? in", (folder / step["stderr_path"]).read_text(encoding="utf-8", errors="replace"))
            step["tests_run"] = int(found.group(1)) if found else 0
            step["passed"] &= step["tests_run"] > 0
        record["steps"].append(step)
        write(folder / "run.json", record)
        return step["passed"]

    passed = True
    try:
        passed &= execute("tests", ["-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"])
        passed &= execute("day2_regression_demo", ["scripts/demo_sandbox.py"])
        output, rebuilt = folder / "dataset", ROOT / "data/processed" / run_id / "rebuild"
        primary = execute("pipeline", ["scripts/run_day3.py", "--output", str(output)])
        repeat = execute("rebuild", ["scripts/run_day3.py", "--output", str(rebuilt)])
        passed &= primary and repeat
        if primary and repeat:
            record["artifacts_sha256"] = hashes(output)
            record["independent_rebuild_identical"] = record["artifacts_sha256"] == hashes(rebuilt)
            passed &= record["independent_rebuild_identical"]
            passed &= execute("eval_cli", ["scripts/eval_agent.py", "--tasks", str(output / "tasks.private.jsonl"),
                                           "--candidates", str(output / "reference.trajectories.jsonl"), "--output", str(folder / "eval_cli")])
        passed &= execute("scaffold", ["scripts/check_scaffold.py"])
        record["source_unchanged_during_run"] = inputs == sources()
        passed &= record["source_unchanged_during_run"]
    except Exception as exc:
        passed = False
        record["runner_error"] = {"type": type(exc).__name__, "message": str(exc)}
    record.update(status="completed" if passed else "failed", finished_at=now(), exit_code=0 if passed else 1)
    write(folder / "run.json", record)
    print(json.dumps({k: record[k] for k in ("run_id", "status", "code_commit", "working_tree_clean", "steps")}, ensure_ascii=False, indent=2))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
