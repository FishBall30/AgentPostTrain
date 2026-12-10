"""Range-contract tests with local byte streams, not download-speed evidence."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
