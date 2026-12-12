"""Fresh remote checkout/environment; reuse verified assets, then run Day 5 once.

This does not claim a fresh model download, vLLM serving, model training, or
byte-identical GPU predictions across environments. Failures and partial formal
reports remain available; an existing report/checkout is never overwritten.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from record_run import ROOT, ZONE, now
from setup_day5 import write


ASSET_PATHS = (
    "artifacts/tokenizers/qwen2.5-1.5b-instruct",
    "artifacts/models/qwen", "artifacts/models/bge",
    "artifacts/wheels/torch-2.11.0+cu128-cp314-cp314-win_amd64.whl",
)
ASSET_PROBE = """
import json,sys
from pathlib import Path
checkout,asset_root=map(Path,sys.argv[1:])
sys.path.insert(0,str(checkout/'src'));sys.path.insert(0,str(checkout/'scripts'))
from agentposttrain.model_assets import verify_model,sha256
from agentposttrain.tokenizer_assets import verify_tokenizer_files
from setup_day5 import TORCH_HASH
result={name:verify_model(asset_root/'artifacts/models'/name,
    checkout/'data/manifests'/('day5_'+name+'.json')) for name in ('qwen','bge')}
result['tokenizer']=verify_tokenizer_files(asset_root/'artifacts/tokenizers/qwen2.5-1.5b-instruct')
wheel=asset_root/'artifacts/wheels/torch-2.11.0+cu128-cp314-cp314-win_amd64.whl'
actual=sha256(wheel)
if actual!=TORCH_HASH:raise ValueError('CUDA wheel hash mismatch')
result['torch_wheel']={'sha256':actual,'size_bytes':wheel.stat().st_size}
print(json.dumps(result,sort_keys=True))
"""
SOURCE_PROBE = """
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
from record_run import sources
print(json.dumps({p:hashlib.sha256(b).hexdigest() for p,b in sources().items()},sort_keys=True))
"""


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def hashes(folder):
    result = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in evidence directory")
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = sha256(path)
    return result


def confirmed_remote(value):
    """Allow only the named GitHub repository, never arbitrary/local URLs."""
    if type(value) is not str or value not in {
        "https://github.com/FishBall30/AgentPostTrain.git",
        "https://github.com/FishBall30/AgentPostTrain",
        "git@github.com:FishBall30/AgentPostTrain.git",
        "git@github.com:FishBall30/AgentPostTrain",
        "ssh://git@github.com/FishBall30/AgentPostTrain.git",
        "ssh://git@github.com/FishBall30/AgentPostTrain",
    }:
        raise ValueError("origin must be the FishBall30/AgentPostTrain GitHub repository")
    return value


def git_at(directory, *arguments):
    return subprocess.check_output(["git", *arguments], cwd=directory, timeout=60,
                                   text=True, encoding="utf-8").strip()


def validate_formal(record, commit):
    required = {"tests", "day2_demo", "day3_regression", "day4_preparation",
                "vllm_platform_preflight", "inference", "scaffold"}
    steps = record.get("steps", [])
    if (record.get("status") != "completed" or record.get("exit_code") != 0
            or record.get("code_commit") != commit or record.get("working_tree_clean") is not True
            or record.get("source_unchanged_during_run") is not True
            or record.get("checks_only") is not False or record.get("evaluation_split") != "test"
            or type(record.get("limit")) is not int or record["limit"] != 0
            or record.get("model_inference_performed") is not True
            or record.get("training_performed") is not False or record.get("vllm_served") is not False
            or len(steps) != len(required) or {step.get("name") for step in steps} != required
            or any(step.get("passed") is not True or step.get("exit_code") != step.get("expected_exit")
                   for step in steps)):
        raise ValueError("formal execution identity, scope, or step result mismatch")
    test = next(step for step in steps if step["name"] == "tests")
    if type(test.get("tests_run")) is not int or test["tests_run"] <= 0:
        raise ValueError("formal run did not execute tests")
    return test["tests_run"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ca-bundle", type=Path,
                        default=Path("C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt"))
    parser.add_argument("--inference-timeout", type=int, default=7200)
    args = parser.parse_args()
    folder, ca = args.output.resolve(), args.ca_bundle.resolve()
    reports = (ROOT / "reports/runs").resolve()
    if (not re.fullmatch(r"[0-9a-f]{40}", args.code_commit)
            or not 60 <= args.inference_timeout <= 7200 or not ca.is_file()
            or folder == reports or not folder.is_relative_to(reports) or folder.exists()):
        parser.error("full SHA, existing CA, timeout 60..7200, and new reports/runs output required")
    if platform.system() != "Windows" or sys.version_info[:2] != (3, 14):
        parser.error("this pinned CUDA verification requires Windows and Python 3.14")
    try:
        remote = confirmed_remote(git_at(ROOT, "remote", "get-url", "origin"))
    except (ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    clone = ROOT / "artifacts/verification" / datetime.now(ZONE).strftime("%Y%m%dT%H%M%S%f") / "AgentPostTrain"
    if clone.exists() or not clone.resolve().is_relative_to((ROOT / "artifacts/verification").resolve()):
        parser.error("fresh clone location is not available")
    folder.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve()
    (folder / "verify_day5_clone.executed.py").write_bytes(script.read_bytes())
    record = {"schema_version": 1, "started_at": now(), "status": "running",
              "code_commit": args.code_commit, "remote_origin": remote, "clone_path": str(clone),
              "orchestrator_sha256": sha256(script), "ca_sha256": sha256(ca), "steps": [],
              "fresh_remote_clone": False, "fresh_environment": False,
              "fresh_model_download": False, "fresh_tokenizer_download": False,
              "asset_policy": "copy locally cached official bytes, verify against clone A manifests before and after copy",
              "asset_source_root": str(ROOT), "assets_reused": False,
              "training_performed": False, "vllm_served": False, "model_inference_performed": False,
              "comparison_scope": "formal report copy bytes; no claim of identical GPU outputs versus development"}
    write(folder / "run.json", record)

    def execute(name, command, cwd, timeout):
        step = {"name": name, "command": command, "cwd": str(cwd), "started_at": now(),
                "timeout_seconds": timeout, "stdout_path": name + ".stdout.txt", "stderr_path": name + ".stderr.txt"}
        env = dict(os.environ)
        env.update(PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GIT_TERMINAL_PROMPT="0")
        with (folder / step["stdout_path"]).open("xb") as out, (folder / step["stderr_path"]).open("xb") as err:
            try:
                process = subprocess.Popen(command, cwd=cwd, stdout=out, stderr=err, env=env,
                                           creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                try:
                    step["exit_code"] = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    step["exit_code"] = 124
                    err.write(b"\nVerifier timeout; terminating this step's process tree.\n"); err.flush()
                    kill = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                          stdout=err, stderr=err, timeout=30)
                    step["process_tree_kill_exit_code"] = kill.returncode
                    process.wait(timeout=30)
            except OSError as error:
                step["exit_code"] = 127
                step["launch_error"] = {"type": type(error).__name__, "message": str(error)}
            finally:
                step["finished_at"] = now()
                step["passed"] = step.get("exit_code") == 0
                record["steps"].append(step)
                write(folder / "run.json", record)
        if not step["passed"]:
            raise RuntimeError(name + " failed; raw output and partial checkout preserved")
        return folder / step["stdout_path"]

    def probe(name, asset_root, python):
        output = execute(name, [str(python), "-c", ASSET_PROBE, str(clone), str(asset_root)], clone, 600)
        return json.loads(output.read_text(encoding="utf-8"))

    formal_dir = None
    try:
        execute("ignored_clone_location", ["git", "check-ignore", "--", clone.relative_to(ROOT).as_posix()], ROOT, 60)
        clone.parent.mkdir(parents=True, exist_ok=False)
        execute("clone", ["git", "clone", "--no-checkout", remote, str(clone)], ROOT, 600)
        execute("checkout", ["git", "checkout", "--detach", args.code_commit], clone, 120)
        clone_remote = confirmed_remote(git_at(clone, "remote", "get-url", "origin"))
        if clone_remote != remote or git_at(clone, "rev-parse", "HEAD") != args.code_commit:
            raise ValueError("clone origin or HEAD mismatch")
        if git_at(clone, "status", "--porcelain=v1", "--untracked-files=all"):
            raise ValueError("fresh checkout is not clean")
        if sha256(clone / "scripts/verify_day5_clone.py") != record["orchestrator_sha256"]:
            raise ValueError("executed verifier differs from source commit A")
        if not (clone / "requirements/day5.lock.txt").is_file():
            raise ValueError("source commit lacks the frozen Day 5 dependency lock")
        record["fresh_remote_clone"] = True
        record["clone_origin_verified"] = clone_remote
        record["assets_before_copy"] = probe("verify_source_assets", ROOT, sys.executable)
        record["asset_copies"] = []
        for relative in ASSET_PATHS:
            source, target = ROOT / relative, clone / relative
            if target.exists() or source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
                raise ValueError("asset target exists or source contains symlinks")
            copied = {"path": relative, "started_at": now(), "status": "copying"}
            record["asset_copies"].append(copied); write(folder / "run.json", record)
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
            copied.update(status="copied", finished_at=now())
            write(folder / "run.json", record)
        record["assets_after_copy"] = probe("verify_copied_assets", clone, sys.executable)
        if record["assets_before_copy"] != record["assets_after_copy"]:
            raise ValueError("copied asset verification differs")
        record["assets_reused"] = True
        venv = clone / ".venv-day5"
        if venv.exists():
            raise ValueError("new checkout unexpectedly has an environment")
        record["environment_absent_before_setup"] = True
        record["dependency_lock_sha256"] = sha256(clone / "requirements/day5.lock.txt")
        execute("environment", [sys.executable, "scripts/setup_day5.py", "--output", str(folder / "environment"),
                                "--ca-bundle", str(ca)], clone, 3600)
        environment = json.loads((folder / "environment/run.json").read_text(encoding="utf-8"))
        if (environment.get("status") != "completed" or environment.get("exit_code") != 0
                or Path(environment["before"]["prefix"]).resolve() != venv.resolve()
                or Path(environment["after"]["prefix"]).resolve() != venv.resolve()
                or environment.get("cached_torch_wheel_sha256") != record["assets_after_copy"]["torch_wheel"]["sha256"]
                or not any(step["name"] == "venv" and step["exit_code"] == 0 for step in environment["steps"])
                or any(step["exit_code"] != 0 for step in environment["steps"])):
            raise ValueError("fresh environment or verified local CUDA wheel installation not established")
        record["fresh_environment"] = True
        record["environment_identity"] = {"prefix": str(venv), "before": environment["before"],
            "after": environment["after"], "cuda_probe": environment["cuda_probe"],
            "record_sha256": sha256(folder / "environment/run.json")}
        python = venv / "Scripts/python.exe"
        before_status = execute("before_formal_git_status", ["git", "status", "--porcelain=v1", "--untracked-files=all"], clone, 60)
        record["clean_before_formal_run"] = not bool(before_status.read_bytes().strip())
        if not record["clean_before_formal_run"]:
            raise ValueError("clone is not clean before formal run")
        before = json.loads(execute("sources_before_formal", [str(python), "-c", SOURCE_PROBE], clone, 60).read_text(encoding="utf-8"))
        prior = set((clone / "reports/runs").glob("*day5"))
        try:
            execute("formal_run", [str(python), "scripts/record_day5.py", "--split", "test", "--limit", "0",
                                    "--timeout", str(args.inference_timeout)], clone, args.inference_timeout + 1200)
        finally:
            fresh = set((clone / "reports/runs").glob("*day5")) - prior
            if len(fresh) == 1:
                formal_dir = fresh.pop()
                record["formal_run"] = formal_dir.name
                destination = ROOT / "reports/runs" / formal_dir.name
                # copytree intentionally refuses an existing destination, including a partial prior copy.
                shutil.copytree(formal_dir, destination)
                original, copied = hashes(formal_dir), hashes(destination)
                record["formal_report_copy"] = {"path": destination.relative_to(ROOT).as_posix(),
                    "files": len(original), "all_bytes_identical": original == copied, "artifacts_sha256": copied}
                write(folder / "run.json", record)
                if original != copied:
                    raise ValueError("formal report copy changed bytes")
            else:
                record["new_formal_directories"] = sorted(path.name for path in fresh)
        if formal_dir is None:
            raise ValueError("formal recorder did not create exactly one Day 5 report")
        formal = json.loads((formal_dir / "run.json").read_text(encoding="utf-8"))
        record["tests_run"] = validate_formal(formal, args.code_commit)
        actual = hashes(formal_dir)
        artifacts = {key: value for key, value in actual.items() if key != "run.json" and not key.startswith("source_snapshot/")}
        if formal.get("artifacts_sha256") != artifacts:
            raise ValueError("formal artifact manifest differs from actual files")
        declared = json.loads((formal_dir / "source_manifest.json").read_text(encoding="utf-8"))
        after = json.loads(execute("sources_after_formal", [str(python), "-c", SOURCE_PROBE], clone, 60).read_text(encoding="utf-8"))
        record["source_unchanged_after_formal_run"] = before == declared == after
        if not record["source_unchanged_after_formal_run"] or git_at(clone, "rev-parse", "HEAD") != args.code_commit:
            raise ValueError("clone source identity changed during formal execution")
        record["after_run_note"] = "new untracked formal reports are expected; source bytes remain unchanged"
        summary = formal["inference_summary"]
        config = json.loads((clone / "configs/day5.json").read_text(encoding="utf-8"))
        tasks = [json.loads(line) for line in (clone / "reports/runs/20261206T123429164852+0800-day3/dataset/tasks.private.jsonl").read_text(encoding="utf-8").splitlines() if line]
        expected_ids = [task["task_id"] for task in tasks if task["split"] == "test"]
        if (summary.get("status") != "completed" or summary.get("exit_code") != 0
                or summary.get("split") != "test" or summary.get("limit") != 0
                or summary.get("task_ids") != expected_ids or len(expected_ids) != 12
                or set(summary.get("arms", {})) != {arm["name"] for arm in config["arms"]}
                or any(arm.get("episodes") != 12 for arm in summary["arms"].values())
                or summary.get("qwen_assets_unchanged") is not True or summary.get("bge_assets_unchanged") is not True
                or summary.get("qwen_backend", {}).get("loaded") is not True
                or summary.get("training_performed") is not False or summary.get("vllm_served") is not False):
            raise ValueError("formal inference coverage or asset identity does not match the frozen protocol")
        record["formal_coverage"] = {"split": "test", "tasks": 12, "arms": len(summary["arms"]),
                                     "episodes": sum(arm["episodes"] for arm in summary["arms"].values())}
        record["model_inference_performed"] = True
        record["assets_after_formal"] = probe("verify_final_assets", clone, python)
        if record["assets_after_formal"] != record["assets_after_copy"]:
            raise ValueError("assets changed while installing or executing")
        record.update(status="completed", exit_code=0)
    except Exception as error:
        record.update(status="failed", exit_code=1, error={"type": type(error).__name__, "message": str(error)})
    record["orchestrator_unchanged"] = sha256(script) == record["orchestrator_sha256"]
    if not record["orchestrator_unchanged"]:
        record.update(status="failed", exit_code=1, error={"type": "ValueError", "message": "verifier changed while running"})
    record["finished_at"] = now()
    record["artifacts_sha256"] = {key: value for key, value in hashes(folder).items() if key != "run.json"}
    write(folder / "run.json", record)
    print(json.dumps({key: record.get(key) for key in ("status", "exit_code", "formal_run", "tests_run", "fresh_environment")}, ensure_ascii=False))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
