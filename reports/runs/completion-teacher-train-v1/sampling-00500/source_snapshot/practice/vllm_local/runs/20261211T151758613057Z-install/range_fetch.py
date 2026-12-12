"""Download pinned official assets in bounded, verified HTTP ranges.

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
import re
import socket
import ssl
import sys
import threading
import time
from urllib import error, parse, request


ROOT = Path(__file__).resolve().parent
CA_BUNDLE = Path("C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt")
CHUNK_BYTES = 8 * 1024 * 1024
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

# Original 7B target restored for the completion phase. Official fixed-revision
# LFS content identities were fetched into completion-bootstrap/metadata-v1.
for _index, _size, _sha in (
    (1, 3945441440, "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7"),
    (2, 3864726352, "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185"),
    (3, 3864726424, "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5"),
    (4, 3556377672, "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd"),
):
    _filename = f"model-{_index:05d}-of-00004.safetensors"
    ASSETS[f"qwen7b-{_index}"] = {
        "url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a35458c702b33eeacc393d103063234e8bc28/" + _filename,
        "size_bytes": _size, "sha256": _sha,
        "target": "artifacts/models/qwen7b/" + _filename,
        "hash_source": "https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct/revision/a09a35458c702b33eeacc393d103063234e8bc28?blobs=true",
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
                     or host.endswith(".xethub.hf.co") or host.endswith(".cdn.hf.co")
                     or host in {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com", "api.nuget.org", "globalcdn.nuget.org", "nuget.azure.cn"}))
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
    if isinstance(exc, DownloadError) and str(exc) == "CHUNK_SIZE_MISMATCH":
        # A prematurely closed, otherwise exact 206 response is retriable.
        # The partial is preserved; each new attempt writes a different file.
        return True
    if isinstance(exc, error.HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    reason = exc.reason if isinstance(exc, error.URLError) else exc
    if isinstance(reason, ssl.SSLEOFError):
        # A peer/proxy closing TLS early is transport failure, not permission
        # to bypass certificate verification. The same finite retry cap applies.
        return True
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


def _bounded_json(path):
    if path.stat().st_size > 8 * 1024 * 1024:
        raise DownloadError("RESUME_RECORD_SIZE_LIMIT")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise DownloadError("RESUME_DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)


def _download_directory(relative):
    if type(relative) is not str or Path(relative).is_absolute():
        raise DownloadError("RESUME_DIRECTORY_OUTSIDE_DOWNLOADS")
    base = (ROOT / "artifacts/downloads").resolve()
    candidate = (ROOT / relative).resolve()
    if (not base.is_relative_to(ROOT.resolve()) or candidate == base
            or not candidate.is_relative_to(base) or not candidate.is_dir()):
        raise DownloadError("RESUME_DIRECTORY_OUTSIDE_DOWNLOADS")
    return candidate


def missing_ranges(spec, chunks):
    expected = ranges(spec["size_bytes"])
    by_index = {index: (start, end) for index, start, end in expected}
    present = set()
    for row in chunks:
        if (type(row) is not dict or any(type(row.get(k)) is not int for k in ("chunk_index", "start", "end"))
                or row["chunk_index"] in present
                or by_index.get(row["chunk_index"]) != (row["start"], row["end"])):
            raise DownloadError("RESUME_RANGE_MISMATCH")
        present.add(row["chunk_index"])
    return [piece for piece in expected if piece[0] not in present]


def resume_chunks(asset, previous_run, folder, deadline, stop, emit):
    """Recheck/copy completed old chunks; an old success summary is not proof.

    Finished attempt records recover chunks omitted from run.json during a
    failure. Missing and failed ranges remain downloads, never zero-filled.
    Every copied file stays inside this repo's ignored download directories.
    """
    previous_run = Path(previous_run).resolve()
    prior = _bounded_json(previous_run)
    if type(prior) is not dict or prior.get("status") not in ("failed", "completed"):
        raise DownloadError("RESUME_RUN_NOT_FINISHED")
    spec = ASSETS[asset]
    if (prior.get("schema_version") != 1 or prior.get("asset") != asset
            or prior.get("specification") != spec or prior.get("chunk_bytes") != CHUNK_BYTES):
        raise DownloadError("RESUME_ASSET_SPECIFICATION_MISMATCH")
    old_folder = _download_directory(prior.get("chunks_directory"))
    base = (ROOT / "artifacts/downloads").resolve()
    folder = Path(folder).resolve()
    if (not base.is_relative_to(ROOT.resolve()) or folder == old_folder or folder == base
            or not folder.is_relative_to(base) or not folder.is_dir()):
        raise DownloadError("RESUME_NEW_DIRECTORY_OUTSIDE_DOWNLOADS")
    run_hash = file_sha256(previous_run)
    attempts_path = previous_run.parent / "attempts.jsonl"
    rows = prior.get("chunks")
    if type(rows) is not list:
        raise DownloadError("RESUME_CHUNK_RECORDS_INVALID")
    rows = list(rows)
    attempts_hash = None
    if attempts_path.exists():
        if attempts_path.stat().st_size > 8 * 1024 * 1024:
            raise DownloadError("RESUME_ATTEMPTS_SIZE_LIMIT")
        attempts_hash = file_sha256(attempts_path)
        if prior.get("attempts_sha256") != attempts_hash:
            raise DownloadError("RESUME_ATTEMPTS_HASH_MISMATCH")
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if type(row) is not dict:
                raise DownloadError("RESUME_CHUNK_RECORDS_INVALID")
            if row.get("status") == "completed":
                rows.append(row)
    by_index = {}
    for row in rows:
        if type(row) is not dict or row.get("status") != "completed":
            raise DownloadError("RESUME_CHUNK_RECORDS_INVALID")
        missing_ranges(spec, [row])  # Validates exact index/range and integer types.
        index = row["chunk_index"]
        expected_size = row["end"] - row["start"] + 1
        name, checksum = row.get("partial"), row.get("sha256")
        if (type(name) is not str or re.fullmatch(fr"chunk-{index:04d}-(?:attempt-[123]|reused)\.part", name) is None
                or type(checksum) is not str or re.fullmatch(r"[0-9a-f]{64}", checksum) is None
                or type(row.get("bytes_written")) is not int or row["bytes_written"] != expected_size):
            raise DownloadError("RESUME_CHUNK_RECORDS_INVALID")
        identity = {k: row[k] for k in ("chunk_index", "start", "end", "partial", "sha256", "bytes_written")}
        if index in by_index and by_index[index] != identity:
            raise DownloadError("RESUME_CONFLICTING_COMPLETED_CHUNKS")
        by_index[index] = identity
    copied = []
    for index, row in sorted(by_index.items()):
        _remaining(deadline, stop)
        source = old_folder / row["partial"]
        if (source.is_symlink() or source.resolve().parent != old_folder
                or not source.is_file() or source.stat().st_size != row["bytes_written"]):
            raise DownloadError("RESUME_CHUNK_PATH_OR_SIZE_MISMATCH")
        name = f"chunk-{index:04d}-reused.part"
        target = folder / name
        event = {"chunk_index": index, "start": row["start"], "end": row["end"],
                 "partial": name, "action": "reused_verified", "started_at": now(),
                 "reused_from": {"run_json": str(previous_run), "run_sha256": run_hash,
                                 "chunk_file": source.relative_to(ROOT.resolve()).as_posix(),
                                 "chunk_sha256": row["sha256"]}}
        digest, size = hashlib.sha256(), 0
        with source.open("rb") as original, target.open("xb") as destination:
            while data := original.read(1024 * 1024):
                _remaining(deadline, stop)
                digest.update(data)
                size += len(data)
                destination.write(data)
        if size != row["bytes_written"] or digest.hexdigest() != row["sha256"]:
            raise DownloadError("RESUME_CHUNK_SHA256_MISMATCH")
        event.update(status="completed", bytes_written=size, sha256=digest.hexdigest(), finished_at=now())
        emit(event)
        copied.append(event)
    metadata = {"run_json": str(previous_run), "run_sha256": run_hash,
                "attempts_sha256": attempts_hash, "reused_chunks": len(copied),
                "reused_bytes": sum(row["bytes_written"] for row in copied),
                "missing_chunks": len(missing_ranges(spec, copied))}
    return copied, metadata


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
    parser.add_argument("--deadline-seconds", type=int, default=DEADLINE_SECONDS,
                        help="Total budget including verification/copy/assembly, 60..10800 seconds")
    parser.add_argument("--resume-run", type=Path, help="Ended failed/completed prior run.json, never a running run")
    args = parser.parse_args()
    if not 60 <= args.deadline_seconds <= 10800:
        parser.error("--deadline-seconds must be in 60..10800")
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
              "deadline_seconds": args.deadline_seconds, "tls_verification": True,
              "ca_bundle": str(CA_BUNDLE), "script_sha256": hashlib.sha256(source).hexdigest(),
              "python": sys.version, "chunks_directory": chunk_dir.relative_to(ROOT).as_posix(),
              "chunks": []}
    write_json(folder / "run.json", record)
    stop, log_lock = threading.Event(), threading.Lock()
    started = time.monotonic()
    deadline = started + args.deadline_seconds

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
        if args.resume_run:
            record["chunks"], record["resume"] = resume_chunks(
                args.asset, args.resume_run, chunk_dir, deadline, stop, emit)
            write_json(folder / "run.json", record)
            print(f"{args.asset}: {len(record['chunks'])} existing chunks reverified and copied", flush=True)
        context = ssl.create_default_context(cafile=str(CA_BUNDLE))

        def opener_factory():
            return request.build_opener(request.HTTPSHandler(context=context), OfficialRedirects())

        futures = []
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for piece in missing_ranges(spec, record["chunks"]):
                futures.append(pool.submit(fetch_chunk, spec, piece, chunk_dir, deadline,
                                           stop, opener_factory, emit))
            try:
                for future in as_completed(futures, timeout=max(0.001, deadline - time.monotonic())):
                    record["chunks"].append(future.result())
                    write_json(folder / "run.json", record)
                    print(f"{args.asset}: {len(record['chunks'])}/{len(ranges(spec['size_bytes']))} chunks verified", flush=True)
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
