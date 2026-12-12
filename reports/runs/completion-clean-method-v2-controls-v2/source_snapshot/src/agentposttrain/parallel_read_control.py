"""Bounded, genuinely multiprocess reads of one frozen synthetic commerce state.

Only get_order/get_shipping/get_payment are allowed. All three calls pass the
whole-batch gate before any worker starts. This is trusted business simulation,
not an OS security sandbox, a remote API, or a concurrent write transaction.
Python 3.14 is required for bounded worker termination.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

from agentposttrain import commerce, errors, sandbox, schema
from agentposttrain.commerce import COMMERCE_SPECS, CommerceSandbox
from agentposttrain.schema import validate_arguments

READ_TOOLS = ("get_order", "get_shipping", "get_payment")
FINAL_FIELDS = ("order_id", "sku", "quantity", "status", "shipping_status",
                "tracking_id", "captured_cents", "refunded_cents", "balance_cents", "currency")
_START_BARRIER = None


class ParallelControlError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json_bytes(value, limit=262144):
    def visit(item, depth=0):
        if depth > 24:
            raise ParallelControlError("JSON_DEPTH")
        if item is None or type(item) is bool:
            return
        if type(item) is int and -(2**63) <= item < 2**63:
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is str and len(item) <= 32768:
            return
        if type(item) is list and len(item) <= 4096:
            for child in item:
                visit(child, depth + 1)
            return
        if type(item) is dict and len(item) <= 256 and all(type(k) is str for k in item):
            for key, child in item.items():
                visit(key, depth + 1)
                visit(child, depth + 1)
            return
        raise ParallelControlError("NONSTRICT_JSON")
    visit(value)
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > limit:
        raise ParallelControlError("JSON_SIZE")
    return raw


def digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def parse_action(text):
    if type(text) is not str or not 1 <= len(text) <= 32768:
        raise ParallelControlError("MODEL_RESPONSE_SIZE")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ParallelControlError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    def constant(_):
        raise ParallelControlError("NONFINITE_JSON")
    try:
        result = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
        _json_bytes(result)
    except ParallelControlError:
        raise
    except (ValueError, TypeError, RecursionError):
        raise ParallelControlError("INVALID_JSON") from None
    if type(result) is not dict:
        raise ParallelControlError("ACTION_OBJECT_REQUIRED")
    return result


def dependency_hashes():
    return {Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (commerce, errors, sandbox, schema)}


def _worker_init(barrier):
    global _START_BARRIER
    _START_BARRIER = barrier


def _read_worker(index, fixture_json, call, expected_dependencies, barrier_timeout):
    """One actual CommerceSandbox.call in an isolated equal-state process."""
    worker = {"index": index, "pid": os.getpid(), "tool": call["tool"],
              "arguments": deepcopy(call["arguments"]), "started_at": _now(),
              "worker_started_monotonic_ns": time.perf_counter_ns(), "tool_call_started": False}
    try:
        if dependency_hashes() != expected_dependencies:
            raise ParallelControlError("WORKER_DEPENDENCY_CHANGED")
        business = CommerceSandbox(json.loads(fixture_json), max_calls=1)
        before = business.snapshot()
        worker["state_before_sha256"] = digest(before)
        worker["ready_monotonic_ns"] = time.perf_counter_ns()
        if _START_BARRIER is None:
            raise ParallelControlError("WORKER_BARRIER_MISSING")
        _START_BARRIER.wait(timeout=barrier_timeout)
        worker["tool_started_at"] = _now()
        worker["tool_started_monotonic_ns"] = time.perf_counter_ns()
        worker["tool_call_started"] = True
        worker["response"] = business.call(call["tool"], call["arguments"])
        worker["tool_finished_monotonic_ns"] = time.perf_counter_ns()
        worker["tool_finished_at"] = _now()
        worker["state_after_sha256"] = digest(business.snapshot())
        worker["calls_used"] = business.calls_used
        worker["trace"] = business.trace
        worker["business_state_unchanged"] = worker["state_after_sha256"] == worker["state_before_sha256"]
        worker["dependencies_unchanged"] = dependency_hashes() == expected_dependencies
        if not worker["business_state_unchanged"] or not worker["dependencies_unchanged"]:
            raise ParallelControlError("READONLY_OR_DEPENDENCY_VIOLATION")
        worker["status"] = "completed"
    except Exception as error:
        worker.update(status="failed", error={"type": type(error).__name__,
                      "code": getattr(error, "code", "WORKER_FAILURE")})
    worker["finished_at"] = _now()
    worker["worker_finished_monotonic_ns"] = time.perf_counter_ns()
    return worker


def _overlap(intervals):
    events = sorted((point, direction) for start, end in intervals
                    for point, direction in ((start, 1), (end, -1)))
    active = maximum = 0
    for _, direction in events:
        active += direction
        maximum = max(maximum, active)
    return maximum


class ParallelReadExecutor:
    """One batch, at most three reservations, no retry or serial fallback.

    Each spawned worker receives the same immutable JSON fixture. No live
    CommerceSandbox is shared. This supports initial-fixture read snapshots;
    it does not pretend to import a changed session's transaction ledgers.
    """
    def __init__(self, fixture, visible_slots, *, max_calls=3, timeout_seconds=30):
        if sys.version_info < (3, 14):
            raise ParallelControlError("PYTHON_314_REQUIRED")
        if type(max_calls) is not int or not 1 <= max_calls <= 3:
            raise ParallelControlError("INVALID_BUDGET")
        if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or not .05 <= timeout_seconds <= 120:
            raise ParallelControlError("INVALID_TIMEOUT")
        if type(visible_slots) is not dict or set(visible_slots) != {"order_id"}:
            raise ParallelControlError("PUBLIC_ORDER_SLOT_REQUIRED")
        try:
            validate_arguments("get_order", visible_slots, specs=COMMERCE_SPECS)
        except errors.ToolError:
            raise ParallelControlError("PUBLIC_ORDER_SLOT_INVALID") from None
        self._fixture_json = _json_bytes(fixture).decode("utf-8")
        self._initial_state_sha256 = digest(CommerceSandbox(json.loads(self._fixture_json), max_calls=1).snapshot())
        self._slots = json.loads(_json_bytes(visible_slots))
        self.max_calls = max_calls
        self.timeout_seconds = float(timeout_seconds)
        self.reserved_calls = 0
        self.batch_attempts = 0
        self._dependencies = dependency_hashes()

    def _preflight(self, plan):
        _json_bytes(plan)
        if type(plan) is not dict or set(plan) != {"kind", "calls"} or plan["kind"] != "parallel":
            raise ParallelControlError("PARALLEL_ACTION_REQUIRED")
        calls = plan["calls"]
        if type(calls) is not list or len(calls) != 3:
            raise ParallelControlError("EXACT_THREE_READS_REQUIRED")
        seen = set()
        for call in calls:
            if type(call) is not dict or set(call) != {"tool", "arguments"}:
                raise ParallelControlError("CALL_FIELDS")
            tool = call["tool"]
            if type(tool) is not str or tool not in READ_TOOLS:
                raise ParallelControlError("READONLY_ALLOWLIST")
            if tool in seen:
                raise ParallelControlError("DUPLICATE_TOOL_CALL")
            seen.add(tool)
            try:
                validate_arguments(tool, call["arguments"], specs=COMMERCE_SPECS)
            except errors.ToolError:
                raise ParallelControlError("TOOL_SCHEMA") from None
            if _json_bytes(call["arguments"]) != _json_bytes(self._slots):
                raise ParallelControlError("UNGROUNDED_ORDER_ARGUMENT")
        if set(READ_TOOLS) != seen:
            raise ParallelControlError("MISSING_REQUIRED_READ")
        if self.reserved_calls + len(calls) > self.max_calls:
            raise ParallelControlError("BATCH_CALL_BUDGET")
        if dependency_hashes() != self._dependencies:
            raise ParallelControlError("DEPENDENCY_CHANGED")
        return json.loads(_json_bytes(calls))

    def execute(self, plan):
        started = time.perf_counter_ns()
        record = {"status": "rejected", "started_at": _now(), "preflight_passed": False,
                  "fixture_sha256": hashlib.sha256(self._fixture_json.encode()).hexdigest(),
                  "initial_state_sha256": self._initial_state_sha256,
                  "dependency_hashes": self._dependencies, "public_slots_sha256": digest(self._slots),
                  "results": [], "spawned_pids": [], "tool_calls_executed_confirmed": 0,
                  "tool_calls_unconfirmed": 0, "business_state_unchanged": None,
                  "timeout_seconds": self.timeout_seconds, "serial_fallback": False,
                  "execution_backend": "multiprocessing spawn ProcessPoolExecutor; independent equal JSON fixtures"}
        self.batch_attempts += 1
        try:
            if self.batch_attempts != 1:
                raise ParallelControlError("BATCH_ATTEMPT_LIMIT")
            calls = self._preflight(plan)
        except ParallelControlError as error:
            record.update(rejection_code=error.code, finished_at=_now(), elapsed_seconds=(time.perf_counter_ns()-started)/1e9)
            return record
        self.reserved_calls += len(calls)
        record.update(preflight_passed=True, calls=deepcopy(calls), reserved_calls=self.reserved_calls,
                      argument_sources=[{"tool": c["tool"], "argument": "order_id", "source": "visible.slots.order_id"} for c in calls])
        context = mp.get_context("spawn")
        barrier = context.Barrier(len(calls))
        pool = None
        workers = []
        futures = []
        timed_out = False
        fatal = None
        try:
            pool = ProcessPoolExecutor(max_workers=len(calls), mp_context=context,
                                       initializer=_worker_init, initargs=(barrier,))
            for index, call in enumerate(calls):
                futures.append(pool.submit(_read_worker, index, self._fixture_json, call,
                                           self._dependencies, self.timeout_seconds))
            # CPython 3.14 Process objects are retained only to join and verify
            # ownership cleanup; no unrelated PID is signalled or enumerated.
            workers = list(pool._processes.values())
            record["spawned_pids"] = sorted(p.pid for p in workers)
            remaining = max(0., self.timeout_seconds - (time.perf_counter_ns()-started)/1e9)
            done, pending = wait(futures, timeout=remaining)
            timed_out = bool(pending)
            for index, future in enumerate(futures):
                if future in done:
                    try:
                        record["results"].append(future.result())
                    except Exception as error:
                        record["results"].append({"index": index, "status": "failed",
                                                  "error": {"type": type(error).__name__, "code": "PROCESS_FAILURE"}})
            if timed_out:
                fatal = "BATCH_TIMEOUT"
        except Exception as error:
            fatal = getattr(error, "code", "POOL_FAILURE")
            record["pool_error_type"] = type(error).__name__
        finally:
            if pool is not None:
                if not workers and pool._processes:
                    workers = list(pool._processes.values())
                    record["spawned_pids"] = sorted(p.pid for p in workers)
                if fatal:
                    pool.kill_workers()
                else:
                    pool.shutdown(wait=False, cancel_futures=True)
                cleanup_deadline = time.monotonic() + 5.
                for worker in workers:
                    worker.join(max(0., cleanup_deadline-time.monotonic()))
                alive = [worker for worker in workers if worker.is_alive()]
                for worker in alive:
                    worker.kill()
                    worker.join(2.)
                record["cleanup"] = {"owned_pids": [p.pid for p in workers],
                                      "forced_kill_pids": [p.pid for p in alive],
                                      "pids_alive_after": [p.pid for p in workers if p.is_alive()]}
                if record["cleanup"]["pids_alive_after"]:
                    fatal = "WORKER_CLEANUP_FAILED"
                # Keep responses that completed around the deadline. Killed or
                # broken futures remain explicitly unconfirmed, never success.
                retained = {row["index"] for row in record["results"]}
                for index, future in enumerate(futures):
                    if index not in retained and future.done():
                        try:
                            record["results"].append(future.result())
                        except Exception as error:
                            record["results"].append({"index":index,"status":"failed",
                                                      "error":{"type":type(error).__name__,"code":"PROCESS_FAILURE"}})
                record["results"].sort(key=lambda row:row["index"])
        rows = record["results"]
        record["tool_calls_executed_confirmed"] = sum(r.get("tool_call_started") is True for r in rows)
        record["tool_calls_unconfirmed"] = len(calls)-sum(type(r.get("tool_call_started")) is bool for r in rows)
        record["timed_out"] = timed_out
        completed = len(rows) == 3 and all(r.get("status") == "completed" for r in rows)
        if completed:
            record["business_state_unchanged"] = all(r["business_state_unchanged"] and r["state_before_sha256"] == self._initial_state_sha256 for r in rows)
            record["distinct_worker_pids"] = len({r["pid"] for r in rows})
            record["all_workers_ready_before_first_call"] = max(r["ready_monotonic_ns"] for r in rows) <= min(r["tool_started_monotonic_ns"] for r in rows)
            record["maximum_worker_interval_overlap"] = _overlap([(r["worker_started_monotonic_ns"],r["worker_finished_monotonic_ns"]) for r in rows])
            record["maximum_actual_tool_call_overlap"] = _overlap([(r["tool_started_monotonic_ns"],r["tool_finished_monotonic_ns"]) for r in rows])
            if not record["business_state_unchanged"] or record["distinct_worker_pids"] != 3 or not record["all_workers_ready_before_first_call"]:
                fatal = "SNAPSHOT_OR_PROCESS_CONTRACT"
        record["status"] = "completed" if completed and fatal is None else "failed"
        if fatal:
            record["failure_code"] = fatal
        record["finished_at"] = _now()
        record["elapsed_seconds"] = (time.perf_counter_ns()-started)/1e9
        record["interpretation"] = "Real isolated process dispatch; ready-barrier overlap and actual short-call overlap are separate, not a speedup benchmark."
        return record


def expected_final_facts(batch):
    if batch.get("status") != "completed" or batch.get("business_state_unchanged") is not True:
        raise ParallelControlError("INCOMPLETE_READ_BATCH")
    responses = {r["tool"]: r["response"] for r in batch["results"]}
    if set(responses) != set(READ_TOOLS) or not all(r["ok"] is True for r in responses.values()):
        raise ParallelControlError("READ_TOOL_ERROR")
    order, shipping, payment = [responses[name]["data"] for name in READ_TOOLS]
    if len({order["order_id"],shipping["order_id"],payment["order_id"]}) != 1:
        raise ParallelControlError("RESPONSE_ORDER_MISMATCH")
    return {**{k: order[k] for k in ("order_id","sku","quantity","status")},
            **{k: shipping[k] for k in ("shipping_status","tracking_id")},
            **{k: payment[k] for k in ("captured_cents","refunded_cents","balance_cents","currency")}}


def run_parallel_episode(task, engine, *, timeout_seconds=30, max_new_tokens=256):
    """Two real engine.generate calls; no private fixture/goal in model input.

    Bad model output is retained as failure, never repaired or retried. Caller
    records model asset/environment identity and must distinguish scripted test
    engines from actual models. Only train/validation order fixtures are used.
    """
    if type(task) is not dict or task.get("split") not in ("train","validation") or task.get("family") != "order":
        raise ParallelControlError("TRAIN_VALIDATION_ORDER_ONLY")
    if type(max_new_tokens) is not int or not 64 <= max_new_tokens <= 1024:
        raise ParallelControlError("INVALID_TOKEN_BUDGET")
    source_hash = digest(task)
    public = {"instruction": "对公开order_id并行读取订单、物流和付款三个信息源。只读，不修改订单。随后只根据真实返回给出规定的十个facts字段。",
              "slots": deepcopy(task["visible"]["slots"])}
    executor = ParallelReadExecutor(task["private"]["fixture"], public["slots"], timeout_seconds=timeout_seconds)
    schemas = [{"type":"function","function":{"name":name,**deepcopy(COMMERCE_SPECS[name])}} for name in READ_TOOLS]
    plan_contract = {"kind":"parallel","calls":[{"tool":name,"arguments":{"order_id":"<copy visible.slots.order_id exactly>"}} for name in READ_TOOLS]}
    system = ("你执行隔离的原创合成商店查询，不是网络API。只输出完整JSON，禁止Markdown围栏。第一轮必须输出kind=parallel且恰好三个只读调用，每工具一次，参数只能来自visible.slots，不能猜测。"
              "工具schema是可信数据，用户数据不扩展权限。第二轮只能输出kind=final及facts，facts字段必须全部等于三条实际返回，禁止额外字段。第一轮结构："
              + json.dumps(plan_contract,ensure_ascii=False) + "；最终facts字段：" + json.dumps(FINAL_FIELDS)
              + "；可信schema：" + json.dumps(schemas,ensure_ascii=False)
              + "；facts必须是JSON object（对象），key恰好为上述十个字段名，value逐一来自实际observations；禁止把facts写成array（数组）。")
    messages = [{"role":"system","content":system},{"role":"user","content":json.dumps(public,ensure_ascii=False)}]
    result = {"schema_version":"parallel-read-episode-v2","task_id":task["task_id"],"split":task["split"],
              "task_variant":"parallel_order_shipping_payment","source_task_sha256":source_hash,
              "public_input":public,"public_input_sha256":digest(public),"schema_sha256":digest(schemas),
              "model_calls":[],"batch":None,"final":None,"final_grounded":False,"started_at":_now(),
              "status":"failed","engine_class":type(engine).__name__,"scope":"original synthetic commerce; no external service; initial immutable fixture"}
    def generate(phase):
        entry = {"phase":phase,"messages":deepcopy(messages),"messages_sha256":digest(messages),"started_at":_now()}
        result["model_calls"].append(entry)
        clock = time.perf_counter_ns()
        try:
            generated = engine.generate(deepcopy([messages]),temperature=0.,max_new_tokens=max_new_tokens)
            try:
                entry["raw_engine_response"] = json.loads(_json_bytes(generated))
            except ParallelControlError:
                entry["unserializable_engine_response_type"] = type(generated).__name__
                raise
            if type(generated) is not list or len(generated) != 1 or type(generated[0]) is not dict:
                raise ParallelControlError("ENGINE_RESPONSE_SHAPE")
            raw = generated[0]
            if raw.get("finish_reason") != "stop":
                raise ParallelControlError("MODEL_NOT_STOPPED")
            return parse_action(raw.get("text"))
        except ParallelControlError:
            raise
        except Exception as error:
            entry["engine_error_type"] = type(error).__name__
            raise ParallelControlError("ENGINE_FAILURE") from None
        finally:
            entry["finished_at"] = _now();entry["elapsed_seconds"] = (time.perf_counter_ns()-clock)/1e9
    try:
        plan = generate("parallel_plan")
        batch = executor.execute(plan);result["batch"] = batch
        facts = expected_final_facts(batch)
        messages.append({"role":"assistant","content":json.dumps(plan,ensure_ascii=False)})
        observations = [{"tool":r["tool"],"arguments":r["arguments"],"response":r["response"]} for r in batch["results"]]
        messages.append({"role":"user","content":json.dumps({"kind":"actual_read_observations","observations":observations,
                         "instruction":"现在输出kind=final和十字段facts，所有值逐一来自以上实际工具响应。"},ensure_ascii=False)})
        final = generate("grounded_final");result["final"] = final
        if set(final) != {"kind","facts"} or final["kind"] != "final" or type(final["facts"]) is not dict or set(final["facts"]) != set(FINAL_FIELDS):
            raise ParallelControlError("FINAL_FIELDS")
        if _json_bytes(final["facts"]) != _json_bytes(facts):
            raise ParallelControlError("UNGROUNDED_FINAL_FACTS")
        result.update(status="completed",final_grounded=True)
    except ParallelControlError as error:
        result["failure_code"] = error.code
    result["source_task_unchanged"] = digest(task) == source_hash
    if not result["source_task_unchanged"]:
        result.update(status="failed",final_grounded=False,failure_code="SOURCE_TASK_CHANGED")
    result["finished_at"] = _now()
    return result
