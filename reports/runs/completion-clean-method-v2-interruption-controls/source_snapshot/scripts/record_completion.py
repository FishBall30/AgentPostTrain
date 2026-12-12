"""Record real completion-stage checks or GPU runs with immutable raw outputs."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_evidence import now, source_identity, verify_source, write_json
from agentposttrain.model_assets import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["checks", "probe", "sample"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--backend", choices=['hf','vllm'], default='hf')
    parser.add_argument("--endpoint", default='http://127.0.0.1:18732')
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--parallel-python",type=Path,help="Optional pinned Python 3.14 for separate parallel-process contracts")
    args = parser.parse_args()
    if not 60 <= args.timeout <= 86400:
        parser.error("timeout must be in [60,86400] seconds")
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty:
        parser.error("commit source or explicitly use development --allow-dirty")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    record = {"status": "running", "started_at": now(), **identity, "steps": [],
              "stage": args.stage, "script_sha256": sha256(Path(__file__)),
              "is_development": not identity["working_tree_clean"]}
    write_json(folder / "source_manifest.json", identity["source_manifest"])
    if not identity["working_tree_clean"]:
        for name in identity["source_manifest"]:
            target = folder / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    def save():
        write_json(folder / "run.json", record)
    def execute(name, command, timeout):
        step = {"name": name, "command": command, "cwd": str(ROOT), "started_at": now(), "status": "running"}
        record["steps"].append(step)
        save()
        env = dict(os.environ)
        env.update(PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_DISABLED="true")
        for key in list(env):
            if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
                env.pop(key,None)
        with (folder / f"{name}.stdout.txt").open("xb") as out, (folder / f"{name}.stderr.txt").open("xb") as err:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=err,
                                       creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=err, stderr=err, timeout=30)
                else:
                    process.kill()
                process.wait(timeout=30)
                code = 124
                err.write(b"\nRecorder timeout; original output retained.\n")
        step.update(exit_code=code, finished_at=now(), status="completed" if code == 0 else "failed",
                    stdout_sha256=sha256(folder / f"{name}.stdout.txt"), stderr_sha256=sha256(folder / f"{name}.stderr.txt"))
        if name in {"tests","parallel_tests"}:
            text = (folder / f"{name}.stderr.txt").read_text(encoding="utf-8", errors="replace")
            match = re.search(r"Ran (\d+) tests? in", text)
            step["test_count"] = int(match.group(1)) if match else 0
            if step["test_count"] == 0 or "\nOK" not in text:
                step["status"] = "failed"
        save()
        if step["status"] != "completed":
            raise RuntimeError(f"{name} failed; original logs retained")
    save()
    try:
        if args.stage == "checks":
            execute("tests", [sys.executable, "-X", "utf8", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"], 600)
            if args.parallel_python is not None:
                if not args.parallel_python.is_file():raise ValueError('explicit parallel interpreter missing')
                execute("parallel_environment", [str(args.parallel_python.resolve()),"-X","utf8","-c",
                    "import sys,platform; assert sys.version_info >= (3,14); print(sys.version); print(platform.platform())"],60)
                execute("parallel_tests", [str(args.parallel_python.resolve()),"-X","utf8","-B","-m","unittest",
                    "discover","-s","tests/py314","-p","test_*.py","-v"],180)
            execute("day2", [sys.executable, "-X", "utf8", "scripts/demo_sandbox.py"], 60)
            execute("day3", [sys.executable, "-X", "utf8", "scripts/run_day3.py", "--output", str(folder / "day3")], 120)
        elif args.stage == "probe":
            execute("probe", [sys.executable, "-X", "utf8", "scripts/probe_qlora.py", "--output", str(folder / "probe")], min(args.timeout, 600))
        else:
            command = [sys.executable, "-X", "utf8", "scripts/sample_completion.py", "--output", str(folder / "sampling"),
                       "--split", args.split, "--limit", str(args.limit), "--batch-size", str(args.batch_size),
                       "--temperature", str(args.temperature),"--backend",args.backend,"--endpoint",args.endpoint]
            # Creating this evidence directory makes the tree nonempty but does
            # not change the already captured source. Child still snapshots and
            # reports its actual worktree state; it never claims a clean tree.
            command.append("--allow-dirty")
            if args.adapter:
                command += ["--adapter", str(args.adapter.resolve())]
            execute("sampling", command, args.timeout)
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, error_type=type(exc).__name__, error=str(exc))
    record["source_unchanged"] = verify_source(ROOT, identity["source_manifest"])
    if not record["source_unchanged"]:
        record.update(status="failed", exit_code=1, source_error="source changed during execution")
    record["finished_at"] = now()
    record["public_artifacts_sha256"] = {p.relative_to(folder).as_posix(): sha256(p) for p in folder.rglob("*")
                                         if p.is_file() and p != folder / "run.json"}
    save()
    print({"status": record["status"], "path": str(folder / "run.json")})
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
