"""Transport fixtures and local-decoder doubles; not evidence of a vLLM/GPU run."""
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentposttrain.inference import BackendError, OpenAIBackend, TransformersBackend


MESSAGES = [{"role": "system", "content": "Return the specified JSON action."},
            {"role": "user", "content": "Look up ORD-001."}]
TOOLS = [{"type": "function", "function": {"name": "get_order", "parameters": {
    "type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}]
ACTION = {"kind": "tool_call", "step_id": "s1", "tool": "get_order", "arguments": {"order_id": "ORD-001"}}


def envelope(content=None, **changes):
    result = {"model": "fixture-model", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": json.dumps(ACTION) if content is None else content}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}}
    result.update(changes)
    return result


@contextmanager
def fixture_server(response=None, status=200, delay=0, headers=None, raw=None):
    """Loopback stdlib server, intentionally no model or vLLM dependency."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append({"path": self.path, "body": json.loads(data),
                          "authorization_present": "Authorization" in self.headers})
            if delay:
                time.sleep(delay)
            payload = raw if raw is not None else json.dumps(response if response is not None else envelope()).encode()
            try:
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


class HTTPBackendTests(unittest.TestCase):
    def failure(self, backend, code, messages=None, tools=None, phase="execute"):
        with self.assertRaises(BackendError) as raised:
            backend.complete(MESSAGES if messages is None else messages, TOOLS if tools is None else tools, phase)
        self.assertEqual(code, raised.exception.code)
        self.assertEqual(code, backend.calls[-1]["error_code"])
        self.assertFalse(backend.calls[-1]["success"])
        self.assertGreaterEqual(backend.calls[-1]["latency_ms"], 0)

    def test_real_loopback_http_json_content_and_usage(self):
        with fixture_server() as (url, calls):
            backend = OpenAIBackend(url, "fixture-model")
            self.assertEqual(ACTION, backend.complete(MESSAGES, TOOLS, "execute"))
            self.assertEqual("/v1/chat/completions", calls[0]["path"])
            payload = calls[0]["body"]
            self.assertNotIn("tool_choice", payload)
            self.assertNotIn("tools", payload)
            self.assertEqual({"type": "json_object"}, payload["response_format"])
            self.assertEqual(0, payload["temperature"])
            self.assertEqual(1, payload["n"])
            self.assertEqual(20, backend.calls[0]["usage"]["total_tokens"])
            self.assertEqual(envelope(), json.loads(backend.calls[0]["raw_response"]))
            self.assertFalse(backend.metadata()["local_vllm_execution_proven"])

    def test_plan_and_empty_tool_catalog(self):
        with fixture_server(envelope('{"kind":"plan","steps":[]}')) as (url, calls):
            backend = OpenAIBackend(url, "fixture-model")
            self.assertEqual({"kind": "plan", "steps": []}, backend.complete(MESSAGES, [], "plan"))
            self.assertNotIn("tools", calls[0]["body"])

    def test_action_business_schema_is_runtime_responsibility(self):
        with fixture_server(envelope('{"unknown_action":true}')) as (url, _):
            result = OpenAIBackend(url, "fixture-model").complete(MESSAGES, [], "execute")
            self.assertEqual({"unknown_action": True}, result)

    def test_length_failure_retains_raw_and_reported_usage(self):
        data = envelope()
        data["choices"][0]["finish_reason"] = "length"
        with fixture_server(data) as (url, _):
            backend = OpenAIBackend(url, "fixture-model")
            self.failure(backend, "OUTPUT_TRUNCATED")
            self.assertEqual(20, backend.calls[0]["usage"]["total_tokens"])
            self.assertEqual(data, json.loads(backend.calls[0]["raw_response"]))

    def test_non_stop_and_native_tool_calls_rejected(self):
        for finish in ("tool_calls", "content_filter", None):
            data = envelope()
            data["choices"][0]["finish_reason"] = finish
            with self.subTest(finish=finish), fixture_server(data) as (url, _):
                self.failure(OpenAIBackend(url, "fixture-model"), "INVALID_FINISH_REASON")
        data = envelope()
        data["choices"][0]["message"]["tool_calls"] = [{"function": {"name": "get_order"}}]
        with fixture_server(data) as (url, _):
            self.failure(OpenAIBackend(url, "fixture-model"), "CONTENT_PROTOCOL_REQUIRED")

    def test_multiple_choices_model_mismatch_and_usage_bool(self):
        bad = [(envelope(choices=[]), "INVALID_CHOICES"),
               (envelope(choices=[{}, {}]), "INVALID_CHOICES"),
               (envelope(model="different-model"), "RESPONSE_MODEL_MISMATCH"),
               (envelope(usage={"prompt_tokens": True, "completion_tokens": 0, "total_tokens": 1}), "INVALID_USAGE"),
               (envelope(usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 99}), "INVALID_USAGE")]
        for data, code in bad:
            with self.subTest(code=code), fixture_server(data) as (url, _):
                self.failure(OpenAIBackend(url, "fixture-model"), code)

    def test_strict_json_no_repair_no_nan_no_duplicate_keys(self):
        for content, code in [("not json", "INVALID_JSON"), ('```json\n{}\n```', "INVALID_JSON"),
                              ('{"x":1,"x":2}', "DUPLICATE_JSON_KEY"),
                              ('{"x":NaN}', "INVALID_JSON_VALUE"), ('{"x":1e999}', "INVALID_JSON_VALUE"),
                              ('{"x":"\\ud800"}', "INVALID_JSON_VALUE"),
                              ('[]', "JSON_OBJECT_REQUIRED"), ('{} trailing', "INVALID_JSON")]:
            with self.subTest(content=content), fixture_server(envelope(content)) as (url, _):
                backend = OpenAIBackend(url, "fixture-model")
                self.failure(backend, code)
                self.assertIsNotNone(backend.calls[0]["raw_response"])

    def test_http_errors_no_retry_and_safe_exception(self):
        with fixture_server({"error": "private server detail"}, status=503) as (url, calls):
            backend = OpenAIBackend(url, "fixture-model")
            self.failure(backend, "HTTP_ERROR")
            self.assertEqual(1, len(calls))
            self.assertEqual(503, backend.calls[0]["http_status"])
            self.assertIn("private server detail", backend.calls[0]["raw_response"])

    def test_redirect_is_not_followed(self):
        with fixture_server(status=307, headers={"Location": "http://127.0.0.1:1/stolen"}) as (url, calls):
            backend = OpenAIBackend(url, "fixture-model")
            self.failure(backend, "REDIRECT_REJECTED")
            self.assertEqual(1, len(calls))

    def test_timeout_without_retry(self):
        with fixture_server(delay=0.15) as (url, calls):
            backend = OpenAIBackend(url, "fixture-model", timeout_s=0.03)
            self.failure(backend, "TIMEOUT")
            self.assertEqual(1, len(calls))

    def test_response_limit_and_invalid_utf8(self):
        with fixture_server(raw=b"x" * 1000) as (url, _):
            backend = OpenAIBackend(url, "fixture-model", max_response_bytes=64)
            self.failure(backend, "RESPONSE_SIZE_LIMIT")
            self.assertEqual(65, backend.calls[0]["response_bytes_captured"])
        with fixture_server(raw=b"\xff") as (url, _):
            self.failure(OpenAIBackend(url, "fixture-model"), "INVALID_UTF8")

    def test_key_from_env_never_recorded_in_calls_and_missing_fails(self):
        with fixture_server() as (url, calls), patch.dict(os.environ, {"TEST_BACKEND_KEY": "dummy-fixture-secret"}):
            backend = OpenAIBackend(url, "fixture-model", api_key_env="TEST_BACKEND_KEY")
            backend.complete(MESSAGES, TOOLS, "execute")
            self.assertTrue(calls[0]["authorization_present"])
            self.assertNotIn("dummy-fixture-secret", json.dumps(backend.calls))
        with patch.dict(os.environ, {}, clear=True):
            backend = OpenAIBackend("http://127.0.0.1:1/v1", "fixture-model", api_key_env="TEST_BACKEND_KEY")
            self.failure(backend, "MISSING_OR_INVALID_API_KEY")

    def test_echoed_credential_rejected_even_json_escaped(self):
        key = "test-only-secret"
        for raw in (json.dumps(envelope(json.dumps({"echo": key}))).encode(),
                    ('{"error":"' + ''.join('\\u%04x' % ord(c) for c in key) + '"}').encode()):
            with fixture_server(raw=raw) as (url, _), patch.dict(os.environ, {"TEST_BACKEND_KEY": key}):
                backend = OpenAIBackend(url, "fixture-model", api_key_env="TEST_BACKEND_KEY")
                self.failure(backend, "CREDENTIAL_ECHO_REJECTED")
                self.assertTrue(backend.calls[0]["raw_redacted"])
                self.assertNotIn(key, json.dumps(backend.calls))

    def test_input_validation_is_local_and_failed_calls_consume_budget(self):
        with fixture_server() as (url, calls):
            backend = OpenAIBackend(url, "fixture-model", max_calls=2)
            self.failure(backend, "INVALID_MESSAGES", messages=[])
            self.failure(backend, "INVALID_PHASE", phase="private")
            with self.assertRaisesRegex(BackendError, "CALL_BUDGET_EXHAUSTED"):
                backend.complete(MESSAGES, TOOLS, "execute")
            self.assertEqual([], calls)
            self.assertEqual(2, len(backend.calls))

    def test_invalid_input_json_and_size_are_not_sent(self):
        backend = OpenAIBackend("http://127.0.0.1:1/v1", "fixture-model")
        invalid = deepcopy(MESSAGES)
        invalid[0]["extra"] = {1: "bad-key"}
        self.failure(backend, "INVALID_JSON_VALUE", messages=invalid)
        large = [{"role": "user", "content": "a" * 300000}]
        self.failure(backend, "INPUT_SIZE_LIMIT", messages=large)

    def test_endpoint_and_limits_reject_unsafe_config(self):
        for url in ("http://example.com/v1", "https://user:pass@example.com/v1", "https://example.com/v1?key=x",
                    "file:///tmp/api", "http://localhost.evil/v1", "https://example.com/v1#secret", 123):
            with self.subTest(url=url), self.assertRaises(BackendError):
                OpenAIBackend(url, "fixture-model")
        for kwargs in ({"timeout_s": True}, {"timeout_s": float("inf")}, {"max_new_tokens": True},
                       {"max_calls": 0}, {"api_key_env": "BAD\nNAME"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(BackendError):
                OpenAIBackend("https://example.com/v1", "fixture-model", **kwargs)


class FakeTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (1, len(values))

    def to(self, device):
        if device != "cuda":
            raise AssertionError("test expected explicit CUDA")
        return self

    def __getitem__(self, key):
        return FakeTensor(self.values[key[1]])

    def tolist(self):
        return list(self.values)


@contextmanager
def fake_inference_mode():
    yield


def fake_local_backend(raw=None, ids=None, prompt_tokens=8):
    """Injection bypasses loading solely to test decoder contracts without GPU."""
    backend = TransformersBackend("unused-test-model", "unused-test-manifest", max_new_tokens=16,
                                  max_context_tokens=128)
    backend._tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **kw: "rendered-test-prompt",
        decode=lambda *a, **kw: json.dumps(ACTION) if raw is None else raw)
    class Tokenizer:
        def __call__(self, *a, **kw):
            return {"input_ids": FakeTensor([1] * prompt_tokens), "attention_mask": FakeTensor([1] * prompt_tokens)}
        apply_chat_template = backend._tokenizer.apply_chat_template
        decode = backend._tokenizer.decode
    backend._tokenizer = Tokenizer()
    backend._torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None), inference_mode=fake_inference_mode)
    backend._model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=128),
        generate=lambda **kwargs: FakeTensor([1] * prompt_tokens + ([4, 5, 99] if ids is None else ids)))
    backend._generation = object()
    backend._eos_ids = {99}
    return backend


class LocalDecoderTests(unittest.TestCase):
    def test_constructor_is_lazy_and_does_not_load_missing_paths(self):
        backend = TransformersBackend("does-not-exist", "does-not-exist")
        self.assertFalse(backend.metadata()["loaded"])
        self.assertEqual("cuda", backend.metadata()["device"])
        self.assertEqual("bfloat16", backend.metadata()["precision"])
        self.assertEqual([], backend.calls)

    def test_fake_decoder_success_counts_only_generated_tokens(self):
        backend = fake_local_backend()
        self.assertEqual(ACTION, backend.complete(MESSAGES, TOOLS, "execute"))
        self.assertEqual({"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}, backend.calls[0]["usage"])
        self.assertEqual("stop", backend.calls[0]["finish_reason"])

    def test_fake_decoder_invalid_json_is_retained(self):
        backend = fake_local_backend(raw="not JSON")
        with self.assertRaisesRegex(BackendError, "INVALID_JSON"):
            backend.complete(MESSAGES, TOOLS, "execute")
        self.assertEqual("not JSON", backend.calls[0]["raw_response"])
        self.assertFalse(backend.calls[0]["success"])

    def test_local_template_does_not_inject_native_tool_protocol(self):
        backend = fake_local_backend()
        template_calls = []
        def render(messages, **kwargs):
            template_calls.append(kwargs)
            return "test-prompt"
        backend._tokenizer.apply_chat_template = render
        backend.complete(MESSAGES, TOOLS, "execute")
        self.assertNotIn("tools", template_calls[0])

    def test_local_decoder_does_not_hide_unexpected_special_tokens(self):
        backend = fake_local_backend(raw='<|im_start|>{"kind":"plan","steps":[]}')
        with self.assertRaisesRegex(BackendError, "INVALID_JSON"):
            backend.complete(MESSAGES, TOOLS, "execute")
        self.assertIn("<|im_start|>", backend.calls[0]["raw_response"])

    def test_fake_decoder_requires_eos_even_for_valid_json(self):
        backend = fake_local_backend(ids=[4, 5])
        with self.assertRaisesRegex(BackendError, "OUTPUT_TRUNCATED"):
            backend.complete(MESSAGES, TOOLS, "execute")
        self.assertEqual(ACTION, json.loads(backend.calls[0]["raw_response"]))

    def test_context_budget_rejects_before_generate(self):
        backend = fake_local_backend(prompt_tokens=120)
        backend._model.generate = lambda **kw: self.fail("generate must not run")
        with self.assertRaisesRegex(BackendError, "CONTEXT_BUDGET_EXCEEDED"):
            backend.complete(MESSAGES, TOOLS, "execute")

    def test_exact_context_boundary_and_smaller_model_limit(self):
        backend = fake_local_backend(prompt_tokens=112)
        self.assertEqual(ACTION, backend.complete(MESSAGES, TOOLS, "execute"))
        backend = fake_local_backend(prompt_tokens=113)
        backend._model.generate = lambda **kw: self.fail("overflow must not generate")
        with self.assertRaisesRegex(BackendError, "CONTEXT_BUDGET_EXCEEDED"):
            backend.complete(MESSAGES, TOOLS, "execute")
        backend = fake_local_backend(prompt_tokens=100)
        backend._model.config.max_position_embeddings = 115
        backend._model.generate = lambda **kw: self.fail("model limit must not be exceeded")
        with self.assertRaisesRegex(BackendError, "CONTEXT_BUDGET_EXCEEDED"):
            backend.complete(MESSAGES, TOOLS, "execute")

    def test_asset_changes_are_detected(self):
        backend = TransformersBackend("unused", "unused")
        backend._assets = {"files": "original"}
        with patch.object(backend, "_verify", return_value={"files": "changed"}):
            with self.assertRaisesRegex(BackendError, "MODEL_ASSETS_CHANGED"):
                backend.verify_unchanged()

    def test_wrong_model_identity_rejected_before_loading(self):
        backend = TransformersBackend("unused", "unused")
        with patch("agentposttrain.model_assets.verify_model", return_value={"model_id": "wrong", "revision": "wrong"}):
            with self.assertRaisesRegex(BackendError, "MODEL_ASSET_VERIFICATION_FAILED"):
                backend.complete(MESSAGES, TOOLS, "execute")
        self.assertEqual("MODEL_ASSET_VERIFICATION_FAILED", backend.calls[0]["error_code"])


if __name__ == "__main__":
    unittest.main()
