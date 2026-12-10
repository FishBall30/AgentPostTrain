"""Run Day 2 checks and preserve real outputs, source identity and exit codes.

Default: require a clean Git worktree. --allow-dirty is for development only and
archives the non-ignored input files so the pre-commit code is not misidentified.
No external service, credentials, model or training is involved.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ZONE = timezone(timedelta(hours=8))


def now() -> str:
    return datetime.now(ZONE).isoformat()


def git(*arguments: str) -> str:
    return subprocess.check_output(["git", *arguments], cwd=ROOT, text=True, encoding="utf-8").strip()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sources() -> dict[str, bytes]:
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).decode("utf-8").split("\0")
    # Previous outputs are not executable inputs and must not be recursively copied.
    return {name: (ROOT / name).read_bytes() for name in sorted(set(names))
            if name and not name.startswith("reports/") and (ROOT / name).is_file()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-dirty", action="store_true", help="Archive a development source snapshot.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-check timeout in seconds (1..600).")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 600:
        parser.error("--timeout must be between 1 and 600")
    dirty = git("status", "--porcelain=v1", "--untracked-files=all")
    if dirty and not args.allow_dirty:
        print("Refusing a dirty worktree: commit code first, or explicitly use --allow-dirty for development.",
              file=sys.stderr)
        return 2
    source_commit = git("rev-parse", "HEAD")
    inputs = sources()
    run_id = datetime.now(ZONE).strftime("%Y%m%dT%H%M%S%f") + "+0800-day2"
    run_dir = ROOT / "reports" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    source_manifest = {name: hashlib.sha256(content).hexdigest() for name, content in inputs.items()}
    write_json(run_dir / "source_manifest.json", source_manifest)
    if dirty:
        for name, content in inputs.items():
            target = run_dir / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    record = {
        "schema_version": 1, "is_template": False, "run_id": run_id,
        "run_type": "day2_sandbox_validation", "status": "running",
        "started_at": now(), "finished_at": None,
        "code_commit": source_commit, "working_tree_clean": not bool(dirty),
        "source_snapshot_path": "source_snapshot" if dirty else None,
        "source_manifest_path": "source_manifest.json",
        "environment": {"python": platform.python_version(), "os": platform.platform(),
                        "git": git("--version"), "dependencies": "Python standard library only"},
        "data": {"data_origin": "synthetic", "path": "data/samples/shop_state.json",
                 "sha256": source_manifest.get("data/samples/shop_state.json")},
        "model": None, "seed": None, "timeout_seconds_per_check": args.timeout,
        "steps": [], "exit_code": None,
        "limitations": ["Scripted tests and synthetic scenarios, not model success rates.",
                        "Timeout faults in the simulator are deterministic injections, not real network deadlines.",
                        "No persistent storage, production service, GPU or model training."],
    }
    write_json(run_dir / "run.json", record)
    stages = [
        ("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]),
        ("demo", [sys.executable, "scripts/demo_sandbox.py"]),
        ("scaffold", [sys.executable, "scripts/check_scaffold.py"]),
    ]
    all_passed = True
    try:
        for name, command in stages:
            step = {"name": name, "command": command, "started_at": now(),
                    "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
            with (run_dir / step["stdout_path"]).open("xb") as stdout, (run_dir / step["stderr_path"]).open("xb") as stderr:
                try:
                    result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                            timeout=args.timeout, check=False)
                    step["exit_code"] = result.returncode
                except subprocess.TimeoutExpired:
                    step["exit_code"] = 124
                    step["timed_out"] = True
                    stderr.write(b"\nrecord_run: check exceeded its configured timeout.\n")
            step["finished_at"] = now()
            step["passed"] = step["exit_code"] == 0
            if name == "tests":
                output = (run_dir / step["stderr_path"]).read_text(encoding="utf-8", errors="replace")
                match = re.search(r"Ran (\d+) tests? in", output)
                step["tests_run"] = int(match.group(1)) if match else 0
                step["passed"] = step["passed"] and step["tests_run"] > 0
            elif name == "demo" and step["passed"]:
                report = json.loads((run_dir / step["stdout_path"]).read_text(encoding="utf-8"))
                step["scenarios_run"] = len(report["scenarios"])
                step["scenarios_passed"] = sum(item["passed"] for item in report["scenarios"])
                step["passed"] = bool(report["passed"] and step["scenarios_run"] > 0)
            all_passed = all_passed and step["passed"]
            record["steps"].append(step)
            write_json(run_dir / "run.json", record)
        unchanged = sources() == inputs
        record["source_unchanged_during_run"] = unchanged
        all_passed = all_passed and unchanged
    except Exception as exc:
        all_passed = False
        record["runner_error"] = {"type": type(exc).__name__, "message": str(exc)}
    record.update(status="completed" if all_passed else "failed", finished_at=now(),
                  exit_code=0 if all_passed else 1)
    write_json(run_dir / "run.json", record)
    print(json.dumps({"run_id": run_id, "status": record["status"], "code_commit": source_commit,
                      "working_tree_clean": not bool(dirty), "steps": record["steps"],
                      "record": str(run_dir.relative_to(ROOT) / "run.json")}, ensure_ascii=False, indent=2))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
