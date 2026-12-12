"""Loopback HTTP integration fixtures, not a model or vLLM execution claim."""
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentposttrain.inference import OpenAIBackend
from agentposttrain.replay import replay
from agentposttrain.runtime import run_episode
from agentposttrain.tasks import generate_tasks


def lookup_response(body):
    """Explicit response fixture derives facts only from the HTTP request."""
    visible, observation, runtime = None, None, None
    for message in body["messages"]:
        if message["role"] != "user":
            continue
        value = json.loads(message["content"])
        if "instruction" in value and "slots" in value:
            visible = value
        if value.get("kind") == "tool_observation":
            observation = value["response"]
        if value.get("kind") == "runtime_plan_state":
            runtime = value
    if runtime["phase"] == "plan":
        return {"kind": "plan", "steps": [{"step_id": "lookup", "goal": "读取订单实际状态",
            "tool": "get_order", "depends_on": []}]}
    if observation is None:
        return {"kind": "tool_call", "step_id": "lookup", "tool": "get_order",
                "arguments": {"order_id": visible["slots"]["order_id"]}}
    return {"kind": "final", "outcome": "reported", "text": "已读取订单状态。",
            "facts": deepcopy(observation["data"])}


@contextmanager
def http_fixture(*, malformed_final=False, timeout_execute=False):
    """Real localhost socket; hand-written responses and usage are test data."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, "body": body})
            action = lookup_response(body)
            if timeout_execute and action["kind"] == "tool_call":
                time.sleep(0.15)
            content = "{invalid-json" if malformed_final and action["kind"] == "final" else json.dumps(action)
            envelope = {"model": "http-runtime-fixture", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            raw = json.dumps(envelope).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # Expected only when the client times out in the timeout test.

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()  # Wait for the bounded delayed handler, avoiding leaked threads.
        worker.join(timeout=2)


class RuntimeHTTPIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.task = next(row for row in generate_tasks() if row["scenario_family"] == "lookup")

    def test_real_http_messages_reach_sandbox_and_replay_grounded_success(self):
        original = deepcopy(self.task)
        with http_fixture() as (url, requests):
            backend = OpenAIBackend(url, "http-runtime-fixture")
            result = run_episode(self.task, backend)
        self.assertEqual(self.task, original)
        self.assertEqual(result["stop_reason"], "final")
        self.assertEqual(result["executed_tool_calls"], 1)
        self.assertEqual(len(requests), 3)
        self.assertTrue(replay(self.task, result["trajectory"])["l2_pass"])
        self.assertTrue(all(row["success"] for row in backend.calls))
        self.assertFalse(backend.metadata()["local_vllm_execution_proven"])
        for request in requests:
            self.assertEqual(request["path"], "/v1/chat/completions")
            body = request["body"]
            self.assertNotIn("tools", body)
            self.assertNotIn("tool_choice", body)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertTrue(all(row["role"] != "tool" and "tool_calls" not in row for row in body["messages"]))
            self.assertIn("get_order", body["messages"][0]["content"])
            self.assertNotIn('"fixture"', json.dumps(body))
            self.assertNotIn(self.task["task_id"], json.dumps(body))
        actual = next(event["response"] for event in result["trajectory"]["events"] if event["role"] == "tool")
        observations = [json.loads(row["content"]) for row in requests[-1]["body"]["messages"]
            if row["role"] == "user" and json.loads(row["content"]).get("kind") == "tool_observation"]
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0]["response"], actual)
        self.assertEqual(result["trajectory"]["events"][-1]["facts"], actual["data"])

    def test_invalid_json_after_actual_tool_execution_preserves_failure_without_repair(self):
        with http_fixture(malformed_final=True) as (url, requests):
            backend = OpenAIBackend(url, "http-runtime-fixture")
            result = run_episode(self.task, backend)
        self.assertEqual(result["stop_reason"], "backend_error")
        self.assertEqual(len(requests), 3)
        self.assertEqual(result["executed_tool_calls"], 1)
        self.assertEqual(backend.calls[-1]["error_code"], "INVALID_JSON")
        self.assertIn("{invalid-json", backend.calls[-1]["raw_response"])
        self.assertFalse(backend.calls[-1]["success"])
        self.assertFalse(any(event.get("kind") == "final" for event in result["trajectory"]["events"]))
        self.assertFalse(replay(self.task, result["trajectory"])["l2_pass"])

    def test_http_timeout_during_action_generation_does_not_execute_or_retry_tool(self):
        with http_fixture(timeout_execute=True) as (url, requests):
            backend = OpenAIBackend(url, "http-runtime-fixture", timeout_s=0.03)
            result = run_episode(self.task, backend)
        self.assertEqual(result["stop_reason"], "backend_error")
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(backend.calls[-1]["error_code"], "TIMEOUT")
        self.assertEqual(result["executed_tool_calls"], 0)
        self.assertEqual(result["trajectory"]["events"], [])
        self.assertFalse(replay(self.task, result["trajectory"])["l2_pass"])


if __name__ == "__main__":
    unittest.main()
