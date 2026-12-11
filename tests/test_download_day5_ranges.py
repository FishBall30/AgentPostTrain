"""Range-contract tests with local byte streams, not download-speed evidence."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import ssl
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import URLError

MODULE = Path(__file__).resolve().parents[1] / "scripts/download_day5_ranges.py"
spec = importlib.util.spec_from_file_location("day5_ranges_tested", MODULE)
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


class Response(io.BytesIO):
    def __init__(self, data, status=206, content_range="bytes 0-3/4"):
        super().__init__(data)
        self.status = status
        self.url = download.ASSETS["qwen"]["url"]
        self.headers = {"Content-Range": content_range, "Content-Length": "4"}


class RangeDownloadTests(unittest.TestCase):
    def test_early_eof_retries_new_files_and_never_accepts_partial(self):
        for payloads, succeeds in (([b"ab", b"abcd"], True), ([b"ab"] * 3, False)):
            with self.subTest(succeeds=succeeds), tempfile.TemporaryDirectory() as temporary:
                calls, events = [], []
                class Opener:
                    def open(self, req, timeout):
                        data = payloads[len(calls)]
                        calls.append(1)
                        return Response(data)
                stop = threading.Event()
                with patch.object(stop, "wait", return_value=False):
                    invoke = lambda: download.fetch_chunk({**download.ASSETS["qwen"], "size_bytes": 4},
                        (0, 0, 3), Path(temporary), time.monotonic()+5, stop, Opener, events.append)
                    if succeeds:
                        result = invoke()
                        self.assertEqual(result["sha256"], hashlib.sha256(b"abcd").hexdigest())
                    else:
                        with self.assertRaisesRegex(download.DownloadError, "CHUNK_SIZE_MISMATCH"):
                            invoke()
                self.assertEqual(len(calls), len(payloads))
                self.assertEqual((Path(temporary)/"chunk-0000-attempt-1.part").read_bytes(), b"ab")
                self.assertEqual(events[0]["status"], "failed")

    def make_resume_fixture(self, root, *, omit_summary=False):
        """Construct a four-byte last chunk; the first 32 MiB is deliberately missing."""
        old = root / "artifacts/downloads/old"
        new = root / "artifacts/downloads/new"
        report = root / "reports/runs/old"
        for folder in (old, new, report):
            folder.mkdir(parents=True)
        name = "chunk-0001-attempt-1.part"
        (old / name).write_bytes(b"efgh")
        tiny_spec = {**download.ASSETS["qwen"], "size_bytes": download.CHUNK_BYTES + 4}
        event = {"chunk_index": 1, "start": download.CHUNK_BYTES, "end": download.CHUNK_BYTES + 3,
                 "partial": name, "sha256": hashlib.sha256(b"efgh").hexdigest(),
                 "bytes_written": 4, "status": "completed"}
        attempts = report / "attempts.jsonl"
        attempts.write_text(json.dumps(event) + "\n", encoding="utf-8")
        record = {"schema_version": 1, "asset": "qwen", "status": "failed",
                  "specification": tiny_spec, "chunk_bytes": download.CHUNK_BYTES,
                  "chunks_directory": "artifacts/downloads/old",
                  "chunks": [] if omit_summary else [event],
                  "attempts_sha256": download.file_sha256(attempts)}
        receipt = report / "run.json"
        download.write_json(receipt, record)
        return tiny_spec, old, new, receipt, record, event

    def test_exact_range_capture_and_reject_200_or_wrong_range(self):
        for status, content_range, code in ((206, "bytes 0-3/4", None),
                (200, "bytes 0-3/4", "RANGE_STATUS_NOT_206"),
                (206, "bytes 0-3/99", "CONTENT_RANGE_MISMATCH")):
            with self.subTest(status=status, range=content_range), tempfile.TemporaryDirectory() as temporary:
                requests, events = [], []
                class Opener:
                    def open(self, req, timeout):
                        requests.append(req)
                        return Response(b"abcd", status, content_range)
                asset = {**download.ASSETS["qwen"], "size_bytes": 4}
                invoke = lambda: download.fetch_chunk(asset, (0, 0, 3), Path(temporary),
                    time.monotonic() + 5, threading.Event(), Opener, events.append)
                if code:
                    with self.assertRaisesRegex(download.DownloadError, code):
                        invoke()
                    self.assertEqual("failed", events[-1]["status"])
                    self.assertEqual(1, len(requests))
                else:
                    result = invoke()
                    self.assertEqual(hashlib.sha256(b"abcd").hexdigest(), result["sha256"])
                    self.assertEqual(b"abcd", (Path(temporary) / result["partial"]).read_bytes())
                    self.assertEqual("bytes=0-3", requests[0].get_header("Range"))

    def test_official_hash_and_no_overwrite_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "chunk-0.part").write_bytes(b"abcd")
            expected = hashlib.sha256(b"abcd").hexdigest()
            chunks = [{"chunk_index": 0, "start": 0, "end": 3, "partial": "chunk-0.part",
                       "bytes_written": 4, "sha256": expected}]
            target = folder / "final.asset"
            asset = {"size_bytes": 4, "sha256": "0" * 64}
            with self.assertRaisesRegex(download.DownloadError, "FINAL_SIZE_OR_OFFICIAL_SHA256_MISMATCH"):
                download.assemble(asset, chunks, folder, target, time.monotonic() + 5, threading.Event())
            self.assertFalse(target.exists())
            (folder / "assembled.verified-pending").rename(folder / "failed-assembly-preserved")
            asset["sha256"] = expected
            result = download.assemble(asset, chunks, folder, target, time.monotonic() + 5, threading.Event())
            self.assertEqual(expected, result["sha256"])
            with self.assertRaisesRegex(download.DownloadError, "FINAL_TARGET_ALREADY_EXISTS"):
                download.assemble(asset, chunks, folder, target, time.monotonic() + 5, threading.Event())
            self.assertEqual(b"abcd", target.read_bytes())

    def test_finite_retries_preserve_attempts_and_reject_untrusted_redirects(self):
        with tempfile.TemporaryDirectory() as temporary:
            events, attempts = [], []
            class Opener:
                def open(self, req, timeout):
                    attempts.append(1)
                    raise TimeoutError("deliberately unlogged signed URL detail")
            stop = threading.Event()
            with patch.object(stop, "wait", return_value=False):
                with self.assertRaises(TimeoutError):
                    download.fetch_chunk({**download.ASSETS["qwen"], "size_bytes": 4}, (0, 0, 3),
                        Path(temporary), time.monotonic() + 5, stop, Opener, events.append)
            self.assertEqual(3, len(attempts))
            self.assertEqual([1, 2, 3], [row["attempt"] for row in events])
            self.assertNotIn("signed URL", str(events))
            self.assertTrue(download.official_url("https://cas-bridge.xethub.hf.co/a?signature=test"))
            self.assertTrue(download.official_url("https://us.aws.cdn.hf.co/a?signature=test"))
            for url in ("http://huggingface.co/x", "https://huggingface.co.evil/x", "https://user:secret@huggingface.co/x",
                        "https://us.aws.cdn.hf.co.evil/x", "https://evilcdn.hf.co/x", "http://us.aws.cdn.hf.co/x"):
                self.assertFalse(download.official_url(url))

    def test_resume_rejects_running_run_and_changed_chunk_hash(self):
        for mutation, expected in (("running", "RESUME_RUN_NOT_FINISHED"),
                                    ("changed_bytes", "RESUME_CHUNK_SHA256_MISMATCH")):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                asset, old, new, receipt, record, event = self.make_resume_fixture(root)
                if mutation == "running":
                    record["status"] = "running"
                    download.write_json(receipt, record)
                else:
                    (old / event["partial"]).write_bytes(b"EVIL")
                with patch.object(download, "ROOT", root), patch.dict(download.ASSETS, {"qwen": asset}):
                    with self.assertRaisesRegex(download.DownloadError, expected):
                        download.resume_chunks("qwen", receipt, new, time.monotonic() + 5, threading.Event(), lambda e: None)
                self.assertTrue((old / event["partial"]).exists())

    def test_resume_rebuilds_from_attempts_but_missing_range_cannot_publish(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            asset, old, new, receipt, record, event = self.make_resume_fixture(root, omit_summary=True)
            emitted = []
            with patch.object(download, "ROOT", root), patch.dict(download.ASSETS, {"qwen": asset}):
                chunks, meta = download.resume_chunks("qwen", receipt, new, time.monotonic() + 5,
                                                      threading.Event(), emitted.append)
                self.assertEqual(1, meta["reused_chunks"])
                self.assertEqual(1, meta["missing_chunks"])
                self.assertEqual([(0, 0, download.CHUNK_BYTES - 1)], download.missing_ranges(asset, chunks))
                self.assertEqual("reused_verified", emitted[0]["action"])
                self.assertNotIn("http_status", emitted[0])
                self.assertNotIn("attempt", emitted[0])
                self.assertEqual(b"efgh", (new / chunks[0]["partial"]).read_bytes())
                self.assertEqual(download.file_sha256(receipt), meta["run_sha256"])
                with self.assertRaisesRegex(download.DownloadError, "CHUNK_COVERAGE_MISMATCH"):
                    download.assemble(asset, chunks, new, new / "final", time.monotonic() + 5, threading.Event())
                self.assertFalse((new / "final").exists())

    def test_resume_rejects_wrong_spec_wrong_range_and_path_escape(self):
        for mutation, expected in (("spec", "RESUME_ASSET_SPECIFICATION_MISMATCH"),
                ("range", "RESUME_RANGE_MISMATCH"), ("directory", "RESUME_DIRECTORY_OUTSIDE_DOWNLOADS"),
                ("file", "RESUME_CHUNK_RECORDS_INVALID")):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                asset, old, new, receipt, record, event = self.make_resume_fixture(root)
                if mutation == "spec":
                    record["specification"] = {**asset, "sha256": "0" * 64}
                elif mutation == "range":
                    record["chunks"][0]["end"] -= 1
                elif mutation == "directory":
                    record["chunks_directory"] = "reports/runs/old"
                else:
                    record["chunks"][0]["partial"] = "../outside.part"
                download.write_json(receipt, record)
                with patch.object(download, "ROOT", root), patch.dict(download.ASSETS, {"qwen": asset}):
                    with self.assertRaisesRegex(download.DownloadError, expected):
                        download.resume_chunks("qwen", receipt, new, time.monotonic() + 5, threading.Event(), lambda e: None)

    def test_tls_eof_has_bounded_retry_but_certificate_failure_does_not(self):
        for reason, expected_attempts in ((ssl.SSLEOFError("test EOF"), 3),
                                         (ssl.SSLCertVerificationError("test untrusted certificate"), 1)):
            with self.subTest(reason=type(reason).__name__), tempfile.TemporaryDirectory() as temporary:
                calls, events = [], []
                class Opener:
                    def open(self, req, timeout):
                        calls.append(1)
                        raise URLError(reason)
                stop = threading.Event()
                with patch.object(stop, "wait", return_value=False):
                    with self.assertRaises(URLError):
                        download.fetch_chunk({**download.ASSETS["qwen"], "size_bytes": 4}, (0, 0, 3),
                            Path(temporary), time.monotonic() + 5, stop, Opener, events.append)
                self.assertEqual(expected_attempts, len(calls))
                self.assertEqual(expected_attempts, len(events))
                self.assertTrue(all(row["reason_type"] == type(reason).__name__ for row in events))


if __name__ == "__main__":
    unittest.main()
