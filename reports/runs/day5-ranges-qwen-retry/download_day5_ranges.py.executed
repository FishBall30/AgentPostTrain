"""Download one of two pinned official assets in bounded, verified HTTP ranges.

This helper never installs packages, resolves versions, replaces final assets,
or resumes an unknown partial. Failed attempts and completed chunks are kept.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import ssl
import sys
import threading
import time
from urllib import error, parse, request


ROOT = Path(__file__).resolve().parents[1]
CA_BUNDLE = Path("C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt")
CHUNK_BYTES = 32 * 1024 * 1024
WORKERS = 8
MAX_ATTEMPTS = 3  # Initial attempt plus at most two retries per chunk.
DEADLINE_SECONDS = 1800
ASSETS = {
    "torch": {
        "url": "https://download-r2.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp314-cp314-win_amd64.whl",
        "size_bytes": 2770971557,
        "sha256": "d6c21797ff75271b4fbdd905e2d703be4ecea5ea5bbdde4d1c201e9c71bc411d",
        "target": "artifacts/wheels/torch-2.11.0+cu128-cp314-cp314-win_amd64.whl",
        "hash_source": "https://download.pytorch.org/whl/cu128/torch/",
    },
    "qwen": {
        "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/model.safetensors",
        "size_bytes": 3087467144,
        "sha256": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
        "target": "artifacts/models/qwen/model.safetensors",
        "hash_source": "https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct/revision/989aa7980e4cf806f80c7fef2b1adb7bc71aa306?blobs=true",
    },
}


class DownloadError(RuntimeError):
    """Code-only error, safe to publish even when a CDN uses signed URLs."""


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(4 * 1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def official_url(url):
    try:
        parsed = parse.urlsplit(url)
        host = (parsed.hostname or "").lower()
        return (parsed.scheme == "https" and parsed.username is None and parsed.password is None
                and parsed.port in (None, 443) and not parsed.fragment
                and (host in {"huggingface.co", "hf.co", "cdn-lfs.huggingface.co",
                              "cdn-lfs-us-1.huggingface.co", "download.pytorch.org", "download-r2.pytorch.org"}
                     or host.endswith(".xethub.hf.co") or host.endswith(".cdn.hf.co")))
    except (ValueError, TypeError):
        return False


class OfficialRedirects(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not official_url(newurl):
            raise DownloadError("REDIRECT_HOST_REJECTED")
        # urllib preserves Range and identity encoding; never log newurl.
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def ranges(size, chunk_bytes=CHUNK_BYTES):
    if type(size) is not int or size <= 0 or type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("positive integer sizes required")
    return [(i, start, min(size - 1, start + chunk_bytes - 1))
            for i, start in enumerate(range(0, size, chunk_bytes))]


def _remaining(deadline, stop):
    remaining = deadline - time.monotonic()
    if stop.is_set():
        raise DownloadError("CANCELLED_AFTER_OTHER_CHUNK_FAILURE")
    if remaining <= 0:
        raise DownloadError("TOTAL_DEADLINE_EXCEEDED")
    return remaining


def _safe_error(exc):
    if isinstance(exc, DownloadError):
        return {"error_type": type(exc).__name__, "error_code": str(exc)}
    result = {"error_type": type(exc).__name__}
    if isinstance(exc, error.HTTPError):
        result["http_status"] = exc.code
    if isinstance(exc, error.URLError):
        result["reason_type"] = type(exc.reason).__name__
    return result


def _retryable(exc):
    if isinstance(exc, error.HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    reason = exc.reason if isinstance(exc, error.URLError) else exc
    if isinstance(reason, (ssl.SSLError, ssl.CertificateError)):
        return False
    return isinstance(reason, (TimeoutError, socket.timeout, ConnectionError, OSError, http.client.HTTPException))


def fetch_chunk(spec, piece, folder, deadline, stop, opener_factory, emit):
    index, start, end = piece
    expected = end - start + 1
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        _remaining(deadline, stop)
        partial = folder / f"chunk-{index:04d}-attempt-{attempt}.part"
        event = {"chunk_index": index, "start": start, "end": end, "attempt": attempt,
                 "started_at": now(), "partial": partial.name, "bytes_written": 0}
        digest = hashlib.sha256()
        try:
            req = request.Request(spec["url"], headers={
                "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                "User-Agent": "AgentPostTrain-day5-fixed-range-downloader/1"})
            with opener_factory().open(req, timeout=min(30.0, _remaining(deadline, stop))) as response:
                event["http_status"] = response.status
                if response.status != 206:
                    raise DownloadError("RANGE_STATUS_NOT_206")
                if not official_url(response.url):
                    raise DownloadError("RESPONSE_HOST_REJECTED")
                expected_range = f"bytes {start}-{end}/{spec['size_bytes']}"
                if response.headers.get("Content-Range") != expected_range:
                    raise DownloadError("CONTENT_RANGE_MISMATCH")
                event["content_range"] = expected_range
                length = response.headers.get("Content-Length")
                if length is not None and length != str(expected):
                    raise DownloadError("CONTENT_LENGTH_MISMATCH")
                if response.headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
                    raise DownloadError("CONTENT_ENCODING_REJECTED")
                with partial.open("xb") as output:
                    while True:
                        remaining = _remaining(deadline, stop)
                        # CPython HTTPResponse uses this socket. Adjust on every
                        # read so a slow stream cannot extend the total deadline.
                        sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
                        if sock is not None:
                            sock.settimeout(min(30.0, remaining))
                        data = response.read1(min(1024 * 1024, expected + 1 - event["bytes_written"]))
                        _remaining(deadline, stop)
                        if not data:
                            break
                        output.write(data)
                        digest.update(data)
                        event["bytes_written"] += len(data)
                        if event["bytes_written"] > expected:
                            raise DownloadError("CHUNK_EXCEEDS_REQUESTED_RANGE")
                if event["bytes_written"] != expected:
                    raise DownloadError("CHUNK_SIZE_MISMATCH")
            event.update(status="completed", sha256=digest.hexdigest(), finished_at=now())
            emit(event)
            return event
        except Exception as exc:
            last_error = exc
            event.update(status="failed", finished_at=now(), **_safe_error(exc))
            emit(event)
            if attempt == MAX_ATTEMPTS or not _retryable(exc):
                raise
            delay = min(float(attempt), _remaining(deadline, stop))
            stop.wait(delay)
    raise last_error


def assemble(spec, chunks, folder, target, deadline, stop):
    """Hash bytes actually merged; publish only after size + official hash pass."""
    if target.exists():
        raise DownloadError("FINAL_TARGET_ALREADY_EXISTS")
    assembled = folder / "assembled.verified-pending"
    digest, size = hashlib.sha256(), 0
    ordered = sorted(chunks, key=lambda row: row["chunk_index"])
    if [(r["chunk_index"], r["start"], r["end"]) for r in ordered] != ranges(spec["size_bytes"]):
        raise DownloadError("CHUNK_COVERAGE_MISMATCH")
    with assembled.open("xb") as output:
        for row in ordered:
            chunk_path = folder / row["partial"]
            chunk_hash, chunk_size = hashlib.sha256(), 0
            with chunk_path.open("rb") as stream:
                while data := stream.read(1024 * 1024):
                    _remaining(deadline, stop)
                    output.write(data)
                    digest.update(data)
                    chunk_hash.update(data)
                    size += len(data)
                    chunk_size += len(data)
            if chunk_size != row["bytes_written"] or chunk_hash.hexdigest() != row["sha256"]:
                raise DownloadError("CHUNK_CHANGED_BEFORE_ASSEMBLY")
        output.flush()
        os.fsync(output.fileno())
    if size != spec["size_bytes"] or digest.hexdigest() != spec["sha256"]:
        raise DownloadError("FINAL_SIZE_OR_OFFICIAL_SHA256_MISMATCH")
    _remaining(deadline, stop)
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # Windows rename refuses an existing destination, including races.
        assembled.rename(target)
    else:
        # link is exclusive on POSIX; unlike rename it never replaces a file.
        os.link(assembled, target)
        assembled.unlink()
    return {"size_bytes": size, "sha256": digest.hexdigest(), "target": str(target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=sorted(ASSETS), required=True)
    parser.add_argument("--output", type=Path, help="New public log directory; must not exist")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.output or ROOT / "reports/runs/day5-range-download" / (stamp + "-" + args.asset)
    folder.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    (folder / "download_day5_ranges.py.executed").write_bytes(source)
    spec = dict(ASSETS[args.asset])
    chunk_dir = ROOT / "artifacts/downloads" / (stamp + "-" + args.asset)
    record = {"schema_version": 1, "status": "running", "started_at": now(),
              "asset": args.asset, "specification": spec, "workers": WORKERS,
              "chunk_bytes": CHUNK_BYTES, "max_attempts_per_chunk": MAX_ATTEMPTS,
              "deadline_seconds": DEADLINE_SECONDS, "tls_verification": True,
              "ca_bundle": str(CA_BUNDLE), "script_sha256": hashlib.sha256(source).hexdigest(),
              "python": sys.version, "chunks_directory": chunk_dir.relative_to(ROOT).as_posix(),
              "chunks": []}
    write_json(folder / "run.json", record)
    stop, log_lock = threading.Event(), threading.Lock()
    started = time.monotonic()
    deadline = started + DEADLINE_SECONDS

    def emit(event):
        with log_lock:
            with (folder / "attempts.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                log.write(json.dumps(event, sort_keys=True) + "\n")
                log.flush()

    try:
        if not CA_BUNDLE.is_file():
            raise DownloadError("TRUSTED_CA_BUNDLE_MISSING")
        record["ca_bundle_sha256"] = file_sha256(CA_BUNDLE)
        if (ROOT / spec["target"]).exists():
            raise DownloadError("FINAL_TARGET_ALREADY_EXISTS")
        chunk_dir.mkdir(parents=True, exist_ok=False)
        context = ssl.create_default_context(cafile=str(CA_BUNDLE))

        def opener_factory():
            return request.build_opener(request.HTTPSHandler(context=context), OfficialRedirects())

        futures = []
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for piece in ranges(spec["size_bytes"]):
                futures.append(pool.submit(fetch_chunk, spec, piece, chunk_dir, deadline,
                                           stop, opener_factory, emit))
            try:
                for future in as_completed(futures, timeout=max(0.001, deadline - time.monotonic())):
                    record["chunks"].append(future.result())
                    write_json(folder / "run.json", record)
                    print(f"{args.asset}: {len(record['chunks'])}/{len(futures)} chunks verified", flush=True)
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
        record["result"] = assemble(spec, record["chunks"], chunk_dir, ROOT / spec["target"], deadline, stop)
        record.update(status="completed", exit_code=0)
    except (Exception, KeyboardInterrupt) as exc:
        stop.set()
        record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      exit_code=130 if isinstance(exc, KeyboardInterrupt) else 1, **_safe_error(exc))
        print("Range download stopped: " + record.get("error_code", record["error_type"]), file=sys.stderr, flush=True)
    record.update(finished_at=now(), elapsed_seconds=time.monotonic() - started)
    if (folder / "attempts.jsonl").exists():
        record["attempts_sha256"] = file_sha256(folder / "attempts.jsonl")
    write_json(folder / "run.json", record)
    print(json.dumps({"status": record["status"], "record": str(folder / "run.json")}), flush=True)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
