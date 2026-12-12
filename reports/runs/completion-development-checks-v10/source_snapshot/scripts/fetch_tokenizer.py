"""Fetch only eight hash-pinned official Qwen tokenizer/profile files, never weights."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.tokenizer_assets import DEFAULT_DIR, MANIFEST, MODEL_ID, REVISION, manifest, verify_file, verify_tokenizer_files


def now():
    return datetime.now(timezone.utc).isoformat()


def official(url):
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    return (parts.scheme == "https" and parts.username is None and parts.password is None
            and parts.port in (None, 443) and (host == "huggingface.co" or host.endswith(".huggingface.co")
                                             or host == "hf.co" or host.endswith(".hf.co")))


class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not official(newurl):
            raise ValueError("refusing redirect outside official HTTPS hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--ca-bundle", type=Path, default=Path(r"C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"))
    parser.add_argument("--output", type=Path, help="New log directory, including outside the checkout.")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    destination = args.tokenizer_dir.resolve()
    allowed = (ROOT / "artifacts/tokenizers").resolve()
    if (not allowed.is_relative_to(ROOT.resolve()) or not destination.is_relative_to(allowed)
            or destination == allowed or not 1 <= args.timeout <= 3600 or not args.ca_bundle.is_file()):
        parser.error("require a tokenizer subdirectory under this checkout's artifacts/tokenizers, valid CA and timeout")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.output.resolve() if args.output else ROOT / "reports/runs/day4-tokenizer-download" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    sources = {"fetch_tokenizer.executed.py": Path(__file__).read_bytes(),
               "tokenizer_assets.executed.py": (ROOT / "src/agentposttrain/tokenizer_assets.py").read_bytes(),
               "qwen_tokenizer.executed.json": MANIFEST.read_bytes()}
    for name, content in sources.items():
        (folder / name).write_bytes(content)
    record = {"schema_version": 1, "status": "running", "started_at": now(), "model_id": MODEL_ID,
              "revision": REVISION, "python": sys.version, "files": [],
              "execution_snapshot_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in sources.items()},
              "scope": "Tokenizer/profile/license/card only; model weights excluded."}

    def save():
        (folder / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")

    with (folder / "stdout.txt").open("x", encoding="utf-8", newline="\n") as stdout, (folder / "stderr.txt").open("x", encoding="utf-8", newline="\n") as stderr:
        try:
            context = ssl.create_default_context(cafile=str(args.ca_bundle))
            record.update(tls_certificate_verification=context.verify_mode == ssl.CERT_REQUIRED,
                          tls_hostname_verification=context.check_hostname,
                          ca_bundle_sha256=hashlib.sha256(args.ca_bundle.read_bytes()).hexdigest())
            opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context), Redirects())
            deadline = time.monotonic() + args.timeout
            destination.mkdir(parents=True, exist_ok=True)
            save()
            for entry in manifest()["files"]:
                started = now()
                target = destination / entry["path"]
                url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{entry['path']}"
                if target.exists():
                    item, action = verify_file(target, entry), "reused_verified"
                else:
                    partial = target.with_name(target.name + ".partial-" + stamp)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("overall download deadline")
                    request = urllib.request.Request(url, headers={"User-Agent": "AgentPostTrain/Day4", "Accept-Encoding": "identity"})
                    with opener.open(request, timeout=60) as response, partial.open("xb") as stream:
                        if response.status != 200 or not official(response.url):
                            raise ValueError("unexpected tokenizer response")
                        count = 0
                        while chunk := response.read(1024 * 1024):
                            if time.monotonic() >= deadline:
                                raise TimeoutError("overall download deadline")
                            count += len(chunk)
                            if count > entry["size_bytes"]:
                                raise ValueError("download exceeds pinned size")
                            stream.write(chunk)
                    item = verify_file(partial, entry)
                    partial.rename(target)
                    action = "downloaded_verified"
                item.update(action=action, source_url=url, started_at=started, finished_at=now())
                record["files"].append(item)
                stdout.write(json.dumps(item) + "\n")
                stdout.flush()
                save()
            record["verified_files"] = verify_tokenizer_files(destination)
            record.update(status="completed", exit_code=0)
        except Exception as exc:
            record.update(status="failed", exit_code=1, error_type=type(exc).__name__)
            stderr.write(json.dumps({"error_type": type(exc).__name__, "message": "fetch failed; original files and partial downloads preserved"}) + "\n")
        record["finished_at"] = now()
        save()
    print(json.dumps({"status": record["status"], "exit_code": record["exit_code"], "record": str(folder / "run.json")}))
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
