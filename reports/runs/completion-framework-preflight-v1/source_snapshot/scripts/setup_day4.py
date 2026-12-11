"""Create this repository's Python 3.14 venv and install hash-locked tokenizer wheels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements/day4.lock.txt"
CA = r"C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"
SPEC = ["transformers==4.57.6", "tokenizers==0.22.2", "Jinja2==3.1.6",
        "numpy==2.5.5", "safetensors==0.8.0", "huggingface-hub==0.36.0"]
FORBIDDEN = {"torch", "torchvision", "torchaudio", "tensorflow", "jax", "jaxlib", "flax"}


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolve-lock", action="store_true", help="Create an initially absent wheel lock.")
    parser.add_argument("--ca-bundle", type=Path, default=Path(CA))
    parser.add_argument("--output", type=Path, help="New log directory; may be outside the checkout.")
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    if platform.system() != "Windows" or sys.version_info[:2] != (3, 14) or sys.maxsize <= 2**32:
        parser.error("this lock requires Windows x64 CPython 3.14")
    if not args.ca_bundle.is_file() or not 1 <= args.timeout <= 3600:
        parser.error("invalid CA bundle or timeout")
    folder = args.output.resolve() if args.output else ROOT / "reports/runs/day4-environment" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).read_bytes()
    (folder / "setup_day4.executed.py").write_bytes(script)
    record = {"schema_version": 1, "status": "running", "started_at": now(), "bootstrap_python": sys.version,
              "script_sha256": hashlib.sha256(script).hexdigest(), "steps": [],
              "tls_verification": True, "ca_bundle_sha256": hashlib.sha256(args.ca_bundle.read_bytes()).hexdigest(),
              "scope": "Tokenizer dependencies only; no torch or model weights."}
    write(folder / "run.json", record)

    def execute(name, command):
        step = {"name": name, "command": command, "cwd": str(ROOT), "started_at": now(),
                "stdout": name + ".stdout.txt", "stderr": name + ".stderr.txt"}
        with (folder / step["stdout"]).open("xb") as out, (folder / step["stderr"]).open("xb") as err:
            try:
                step["exit_code"] = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step["exit_code"] = 124
                err.write(b"\nsetup_day4: step timeout.\n")
        step["finished_at"] = now()
        record["steps"].append(step)
        write(folder / "run.json", record)
        if step["exit_code"]:
            raise RuntimeError(name + " failed; original stdout/stderr retained")
        return folder / step["stdout"]

    try:
        venv = (ROOT / ".venv").resolve()
        if not venv.is_relative_to(ROOT.resolve()):
            raise ValueError(".venv must not redirect outside this checkout")
        python = ROOT / ".venv/Scripts/python.exe"
        record["venv_created"] = not python.exists()
        if not python.exists():
            if (ROOT / ".venv").exists():
                raise ValueError("incomplete existing .venv; refusing to overwrite")
            execute("venv", [sys.executable, "-m", "venv", str(ROOT / ".venv")])
        probe = "import sys,json,importlib.metadata as m;print(json.dumps({'python':sys.version,'version_info':list(sys.version_info[:3]),'prefix':sys.prefix,'packages':dict(sorted((d.metadata['Name'],d.version) for d in m.distributions()))}))"
        before = json.loads(execute("environment_before", [str(python), "-B", "-c", probe]).read_text(encoding="utf-8"))
        if before["version_info"][:2] != [3, 14] or Path(before["prefix"]).resolve() != venv:
            raise ValueError("existing interpreter is not this checkout's Python 3.14 venv")
        if any(name.lower() in FORBIDDEN or name.lower().startswith("nvidia-") for name in before["packages"]):
            raise ValueError("existing venv contains forbidden model-runtime dependencies")
        record["environment_before"] = before
        pip = [str(python), "-m", "pip", "--isolated", "install", "--only-binary=:all:", "--index-url", "https://pypi.org/simple", "--cert", str(args.ca_bundle.resolve())]
        if args.resolve_lock:
            if LOCK.exists():
                raise FileExistsError("lock already exists; refusing to replace")
            resolver = folder / "resolver.json"
            execute("resolve", pip + ["--dry-run", "--ignore-installed", "--report", str(resolver), *SPEC])
            pins = []
            for package in json.loads(resolver.read_text(encoding="utf-8"))["install"]:
                name, version = package["metadata"]["name"], package["metadata"]["version"]
                info = package["download_info"]
                url = urlsplit(info["url"])
                if (url.scheme != "https" or url.hostname != "files.pythonhosted.org" or not url.path.endswith(".whl")
                        or name.lower() in FORBIDDEN or name.lower().startswith("nvidia-")):
                    raise ValueError("resolver selected an unauthorized dependency or source")
                digest = info["archive_info"]["hashes"]["sha256"]
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError("missing wheel SHA256")
                pins.append((name.lower(), f"{name}=={version} --hash=sha256:{digest}"))
            with LOCK.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write("# Windows x64 CPython 3.14; tokenizer only; all transitive official PyPI wheels.\n")
                stream.write("\n".join(line for _, line in sorted(pins)) + "\n")
        lock_bytes = LOCK.read_bytes()
        record["lock_sha256"] = hashlib.sha256(lock_bytes).hexdigest()
        (folder / "day4.lock.executed.txt").write_bytes(lock_bytes)
        execute("install", pip + ["--require-hashes", "-r", str(LOCK)])
        execute("pip_check", [str(python), "-m", "pip", "check"])
        after = json.loads(execute("environment_after", [str(python), "-B", "-c", probe]).read_text(encoding="utf-8"))
        record["environment_after"] = after
        if any(name.lower() in FORBIDDEN or name.lower().startswith("nvidia-") for name in after["packages"]):
            raise ValueError("model runtime was unexpectedly installed")
        execute("import_smoke", [str(python), "-B", "-c", "import json,transformers,tokenizers,jinja2;from transformers import AutoTokenizer;print(json.dumps({'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,'jinja2':jinja2.__version__,'auto_tokenizer_import':True}))"])
        record.update(status="completed", exit_code=0)
    except Exception as exc:
        record.update(status="failed", exit_code=1, error={"type": type(exc).__name__, "message": str(exc)})
    record["finished_at"] = now()
    write(folder / "run.json", record)
    print(json.dumps({"status": record["status"], "exit_code": record["exit_code"], "record": str(folder / "run.json")}))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
