"""Author controls: fake HTTP only; zero real network/model/GPU requests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib import error

STAGE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('probe_logging_stage', STAGE / 'record_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def response_body(text='fixture response', tokens=4):
    return json.dumps({'choices': [{'message': {'role': 'assistant', 'content': text}}],
                       'usage': {'completion_tokens': tokens, 'prompt_tokens': 7}}).encode()


class Response:
    status = 200
    def __init__(self, body): self.body = body
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self): return self.body


class Opener:
    def __init__(self, action): self.action = action
    def open(self, req, timeout): return self.action(req, timeout)


class LoggingControls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.output = Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()
    def ask(self, index=0, phase='concurrency-1', action=None):
        return probe.ask(index, base='http://127.0.0.1:1', output=self.output, phase=phase,
                         opener_factory=lambda: Opener(action or (lambda req, timeout: Response(response_body()))))
    def paths(self, phase='concurrency-1', index=0):
        folder = self.output / 'requests' / phase
        return folder / f'request-{index:03d}.response.bin', folder / f'request-{index:03d}.receipt.json'

    def test_success_raw_precedes_parse_and_latency_precedes_writes(self):
        raw = response_body('原样响应')
        original_loads = json.loads
        raw_path, receipt_path = self.paths()
        captured = []
        def fake_http(req, timeout):
            captured.append(original_loads(req.data)); self.assertEqual(timeout, 90)
            return Response(raw)
        def checked_parse(value, *args, **kwargs):
            self.assertEqual(raw_path.read_bytes(), raw)
            self.assertEqual(clock.call_count, 2)
            return original_loads(value, *args, **kwargs)
        original_open = Path.open
        def checked_open(path, mode='r', *args, **kwargs):
            if path.suffix == '.bin' and mode == 'xb':
                self.assertEqual(clock.call_count, 2)
            return original_open(path, mode, *args, **kwargs)
        with patch.object(probe.time, 'perf_counter', side_effect=[10., 10.75]) as clock:
            with patch.object(probe.json, 'loads', side_effect=checked_parse), patch.object(Path, 'open', checked_open):
                result = self.ask(action=fake_http)
        self.assertEqual(result['latency_seconds'], .75)
        self.assertEqual(captured[0], {'model': 'portfolio-local-qwen', 'messages': [{'role': 'user', 'content':
            '编号 0。请用简短中文说明：工具调用出现超时后，为什么要先确认是否已经提交，而不能立即换一个幂等键重试？'}],
            'temperature': 0, 'max_tokens': 64, 'stream': False})
        receipt = original_loads(receipt_path.read_text(encoding='utf8'))
        self.assertEqual(receipt['status'], 'completed')
        self.assertEqual(receipt['usage']['completion_tokens'], 4)
        self.assertEqual(receipt['response_raw_sha256'], hashlib.sha256(raw).hexdigest())

    def test_bad_json_keeps_exact_body_and_failed_receipt(self):
        raw = b'{"choices": broken JSON \xff'
        with self.assertRaises((json.JSONDecodeError, UnicodeDecodeError)):
            self.ask(action=lambda req, timeout: Response(raw))
        body, receipt = self.paths()
        self.assertEqual(body.read_bytes(), raw)
        row = json.loads(receipt.read_text(encoding='utf8'))
        self.assertEqual(row['status'], 'failed'); self.assertEqual(row['failure_stage'], 'json_parse')
        self.assertIsNone(row.get('response')); self.assertEqual(row['request']['max_tokens'], 64)

    def test_invalid_usage_does_not_destroy_response(self):
        raw = response_body(tokens=True)
        with self.assertRaisesRegex(ValueError, 'missing actual'):
            self.ask(action=lambda req, timeout: Response(raw))
        body, receipt = self.paths()
        self.assertEqual(body.read_bytes(), raw)
        self.assertEqual(json.loads(receipt.read_text(encoding='utf8'))['failure_stage'], 'response_validation')

    def test_http_error_body_and_status_are_retained(self):
        raw = b'{"error":"mock overload"}'
        def fail(req, timeout):
            raise error.HTTPError(req.full_url, 503, 'fixture only', {}, io.BytesIO(raw))
        with self.assertRaises(error.HTTPError): self.ask(action=fail)
        body, receipt = self.paths()
        self.assertEqual(body.read_bytes(), raw)
        row = json.loads(receipt.read_text(encoding='utf8'))
        self.assertEqual(row['http_status'], 503); self.assertEqual(row['failure_stage'], 'http_status')

    def test_transport_error_has_receipt_without_invented_body(self):
        def fail(req, timeout): raise error.URLError('fixture transport failure')
        with self.assertRaises(error.URLError): self.ask(action=fail)
        body, receipt = self.paths()
        self.assertFalse(body.exists())
        row = json.loads(receipt.read_text(encoding='utf8'))
        self.assertIsNone(row['response_raw_path']); self.assertIsNone(row['http_status'])
        self.assertEqual(row['failure_stage'], 'http_request')

    def test_all_phases_have_distinct_files_and_fixed_request_counts(self):
        self.ask(-1, 'warmup')
        for concurrency in (1, 4):
            phase = f'concurrency-{concurrency}'
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows = list(pool.map(lambda i: self.ask(i, phase), range(16)))
            self.assertEqual({r['index'] for r in rows}, set(range(16)))
        self.assertEqual(len(list(self.output.glob('requests/*/*.request.json'))), 33)
        self.assertEqual(len(list(self.output.glob('requests/*/*.response.bin'))), 33)
        receipts = list(self.output.glob('requests/*/*.receipt.json'))
        self.assertEqual(len(receipts), 33)
        self.assertTrue(all(json.loads(p.read_text(encoding='utf8'))['status'] == 'completed' for p in receipts))

    def test_failed_batch_still_preserves_every_finished_thread(self):
        reached_http = []
        lock = threading.Lock()
        first_wave = threading.Barrier(4)
        def run(i):
            def actual_mock_request(req, timeout):
                with lock: reached_http.append(i)
                if i < 4: first_wave.wait(timeout=5)
                return Response(b'not json' if i == 0 else response_body())
            return self.ask(i, 'concurrency-4', actual_mock_request)
        with self.assertRaises(json.JSONDecodeError):
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(run, range(16)))
        # map cancels queued work after failure; count actual requests, never
        # invent outputs for the planned indices which did not start.
        self.assertGreaterEqual(len(reached_http), 4)
        self.assertEqual(len(list(self.output.glob('requests/*/*.response.bin'))), len(reached_http))
        rows = [json.loads(p.read_text(encoding='utf8')) for p in self.output.glob('requests/*/*.receipt.json')]
        self.assertEqual({r['index'] for r in rows}, set(reached_http))
        self.assertEqual(sum(r['status'] == 'completed' for r in rows), len(reached_http)-1)
        self.assertEqual(sum(r['status'] == 'failed' for r in rows), 1)

    def test_duplicate_identity_and_invalid_phase_never_send_http(self):
        self.ask()
        raw, receipt = self.paths(); before = (raw.read_bytes(), receipt.read_bytes())
        def forbidden(req, timeout): self.fail('duplicate/invalid request reached HTTP')
        with self.assertRaises(FileExistsError): self.ask(action=forbidden)
        with self.assertRaises(ValueError): self.ask(phase='../escape', action=forbidden)
        self.assertEqual(before, (raw.read_bytes(), receipt.read_bytes()))


if __name__ == '__main__': unittest.main()
