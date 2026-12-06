"""Verify the published code in a fresh checkout using only Python's standard library."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--commit", required=True)
parser.add_argument("--reference", required=True, type=Path)
args = parser.parse_args()
here = Path(__file__).resolve().parent
root = here.parents[2]
reference = json.loads((args.reference.resolve() / "run.json").read_text(encoding="utf-8"))
if not re.fullmatch(r"[0-9a-f]{40}", args.commit) or reference["code_commit"] != args.commit or not reference["working_tree_clean"] or reference["status"] != "completed":
    parser.error("require a completed clean run of the full requested code SHA")
if (here / "verification.json").exists():
    raise SystemExit("Refusing to overwrite old verification evidence")
checkout = Path(tempfile.mkdtemp(prefix="agentposttrain-day3-")) / "AgentPostTrain"
now = lambda: datetime.now(timezone(timedelta(hours=8))).isoformat()
record = {"is_template": False, "status": "running", "started_at": now(), "expected_commit": args.commit,
          "reference_run_id": reference["run_id"], "clone_path": str(checkout),
          "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "steps": []}


def save():
    (here / "verification.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def execute(name, command, cwd):
    step = {"name": name, "command": command, "started_at": now(),
            "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
    with (here / step["stdout_path"]).open("xb") as out, (here / step["stderr_path"]).open("xb") as err:
        try:
            step["exit_code"] = subprocess.run(command, cwd=cwd, stdout=out, stderr=err, timeout=120).returncode
        except subprocess.TimeoutExpired:
            step["exit_code"] = 124
            err.write(b"\nVerifier timed out.\n")
    step["finished_at"] = now()
    record["steps"].append(step)
    save()
    if step["exit_code"]:
        raise RuntimeError(f"{name} failed: {step['exit_code']}")


save()
try:
    execute("clone", ["git", "clone", "--quiet", "https://github.com/FishBall30/AgentPostTrain.git", str(checkout)], root)
    execute("checkout", ["git", "checkout", "--quiet", "--detach", args.commit], checkout)
    record["actual_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if record["actual_commit"] != args.commit:
        raise RuntimeError("wrong commit checked out")
    execute("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"], checkout)
    match = re.search(r"Ran (\d+) tests? in", (here / "tests.stderr.txt").read_text(encoding="utf-8"))
    record["tests_run"] = int(match.group(1)) if match else 0
    if not record["tests_run"]:
        raise RuntimeError("no tests executed")
    execute("day2_demo", [sys.executable, "scripts/demo_sandbox.py"], checkout)
    output = checkout / "data/processed/clean-clone"
    execute("pipeline", [sys.executable, "scripts/run_day3.py", "--output", str(output)], checkout)
    actual = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(output.rglob("*")) if p.is_file()}
    record["artifacts_compared"] = len(actual)
    record["actual_artifacts_sha256"] = actual
    record["all_artifact_hashes_match"] = actual == reference["artifacts_sha256"]
    if not record["all_artifact_hashes_match"]:
        raise RuntimeError("fresh checkout pipeline differs from reference")
    execute("eval_cli", [sys.executable, "scripts/eval_agent.py", "--tasks", str(output / "tasks.private.jsonl"),
                         "--candidates", str(output / "reference.trajectories.jsonl"), "--output", str(checkout / "data/processed/clean-eval")], checkout)
    execute("scaffold", [sys.executable, "scripts/check_scaffold.py"], checkout)
    record["working_tree_clean_after_checks"] = not subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout).strip()
    if not record["working_tree_clean_after_checks"]:
        raise RuntimeError("verification modified checkout files")
    record["status"] = "completed"
except Exception as exc:
    record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
finally:
    record.update(finished_at=now(), exit_code=0 if record["status"] == "completed" else 1)
    save()
    print(json.dumps({key: value for key, value in record.items() if key != "actual_artifacts_sha256"}, ensure_ascii=False, indent=2))
raise SystemExit(record["exit_code"])
