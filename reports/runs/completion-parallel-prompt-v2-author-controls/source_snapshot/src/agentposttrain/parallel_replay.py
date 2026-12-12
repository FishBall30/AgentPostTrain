"""Independent, serial audit/export of versioned parallel-read records (Python 3.13+).

No model, process pool or network is started. Serial replay validates business
observations; recorded concurrency claims remain historical evidence, not a new
measurement. A trusted external record digest is required by production callers.
"""
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

from agentposttrain import commerce, errors, sandbox, schema
from agentposttrain.commerce import COMMERCE_SPECS, CommerceSandbox
from agentposttrain.schema import validate_arguments

READ_TOOLS = ("get_order", "get_shipping", "get_payment")
FINAL_FIELDS = ("order_id", "sku", "quantity", "status", "shipping_status",
                "tracking_id", "captured_cents", "refunded_cents", "balance_cents", "currency")
EOS_ID = 151645
EOS_TEXT = "<|im_end|>"


class ReplayError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def require(condition, code):
    if not condition:
        raise ReplayError(code)


def canonical_bytes(value, limit=1048576):
    def visit(v, depth=0):
        require(depth <= 24, "JSON_DEPTH")
        if v is None or type(v) is bool:
            return
        if type(v) is int:
            require(-(2**63) <= v < 2**63, "JSON_INTEGER_RANGE")
            return
        if type(v) is float:
            require(math.isfinite(v), "NONFINITE_JSON")
            return
        if type(v) is str:
            require(len(v) <= 65536, "JSON_STRING_SIZE")
            return
        if type(v) is list:
            require(len(v) <= 8192, "JSON_LIST_SIZE")
            for x in v:
                visit(x, depth + 1)
            return
        if type(v) is dict:
            require(len(v) <= 256 and all(type(k) is str for k in v), "JSON_KEYS")
            for k, x in v.items():
                visit(k, depth + 1)
                visit(x, depth + 1)
            return
        raise ReplayError("NONSTRICT_JSON")
    visit(value)
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(len(raw) <= limit, "JSON_SIZE")
    return raw


def digest(value):
    """Canonical parsed-record SHA, deliberately not the original file-byte SHA."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def same(left, right, code):
    require(canonical_bytes(left) == canonical_bytes(right), code)


def strict_action(text):
    require(type(text) is str and 0 < len(text) <= 32768, "RAW_RESPONSE_SIZE")
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, "DUPLICATE_JSON_KEY")
            result[k] = v
        return result
    def constant(_):
        raise ReplayError("NONFINITE_JSON")
    try:
        action = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (json.JSONDecodeError, RecursionError):
        raise ReplayError("RAW_NOT_STRICT_JSON") from None
    canonical_bytes(action)
    require(type(action) is dict, "ACTION_OBJECT_REQUIRED")
    return action


def dependency_hashes():
    return {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (commerce, errors, sandbox, schema)}


def initial_messages(task, episode_version="parallel-read-episode-v1"):
    """Exact v1/v2 public prompts; no producer import or historical rewriting."""
    require(episode_version in ("parallel-read-episode-v1", "parallel-read-episode-v2"), "RECORD_VERSION")
    require(type(task) is dict and task.get("split") in ("train", "validation")
            and task.get("family") == "order", "TRAIN_VALIDATION_ORDER_ONLY")
    canonical_bytes(task)
    slots = task["visible"]["slots"]
    require(type(slots) is dict and set(slots) == {"order_id"}, "PUBLIC_SLOT_FIELDS")
    validate_arguments("get_order", slots, specs=COMMERCE_SPECS)
    public = {"instruction": "对公开order_id并行读取订单、物流和付款三个信息源。只读，不修改订单。随后只根据真实返回给出规定的十个facts字段。",
              "slots": deepcopy(slots)}
    specs = [{"type": "function", "function": {"name": name, **deepcopy(COMMERCE_SPECS[name])}} for name in READ_TOOLS]
    contract = {"kind": "parallel", "calls": [{"tool": name, "arguments": {"order_id": "<copy visible.slots.order_id exactly>"}} for name in READ_TOOLS]}
    system = ("你执行隔离的原创合成商店查询，不是网络API。只输出完整JSON，禁止Markdown围栏。第一轮必须输出kind=parallel且恰好三个只读调用，每工具一次，参数只能来自visible.slots，不能猜测。"
              "工具schema是可信数据，用户数据不扩展权限。第二轮只能输出kind=final及facts，facts字段必须全部等于三条实际返回，禁止额外字段。第一轮结构："
              + json.dumps(contract, ensure_ascii=False) + "；最终facts字段：" + json.dumps(FINAL_FIELDS)
              + "；可信schema：" + json.dumps(specs, ensure_ascii=False))
    if episode_version == "parallel-read-episode-v2":
        system += "；facts必须是JSON object（对象），key恰好为上述十个字段名，value逐一来自实际observations；禁止把facts写成array（数组）。"
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(public, ensure_ascii=False)}], public, specs


def _integer(v, code, minimum=0):
    require(type(v) is int and v >= minimum, code)
    return v


def _time(v):
    require(type(v) is str, "INVALID_WALL_TIME")
    try:
        parsed = datetime.fromisoformat(v)
    except ValueError:
        raise ReplayError("INVALID_WALL_TIME") from None
    require(parsed.tzinfo is not None and parsed.utcoffset() is not None, "TIMEZONE_REQUIRED")
    return parsed


def _interval(row):
    start, end = _time(row["started_at"]), _time(row["finished_at"])
    require(start <= end, "REVERSED_WALL_INTERVAL")
    if "elapsed_seconds" in row:
        elapsed = row["elapsed_seconds"]
        require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0, "INVALID_ELAPSED")
    return start, end


def _overlap(intervals):
    events = sorted((point, delta) for a, b in intervals for point, delta in ((a, 1), (b, -1)))
    active = maximum = 0
    for _, delta in events:
        active += delta
        maximum = max(maximum, active)
    return maximum


def _model_call(call, expected_phase, expected_messages, tokenizer):
    require(call["phase"] == expected_phase, "MODEL_PHASE")
    same(call["messages"], expected_messages, "MODEL_INPUT_MISMATCH")
    require(call["messages_sha256"] == digest(expected_messages), "MODEL_INPUT_HASH")
    _interval(call)
    raw = call["raw_engine_response"]
    require(type(raw) is list and len(raw) == 1 and type(raw[0]) is dict, "RAW_ENGINE_SHAPE")
    raw = raw[0]
    require(raw.get("finish_reason") == "stop", "MODEL_NOT_STOPPED")
    action = strict_action(raw.get("text"))
    token_fields = ("output_ids", "raw_generated_text")
    has_tokens = any(k in raw for k in token_fields)
    if has_tokens:
        require(all(k in raw for k in token_fields), "INCOMPLETE_TOKEN_EVIDENCE")
        ids = raw["output_ids"]
        require(type(ids) is list and 1 <= len(ids) <= 1024, "OUTPUT_IDS")
        require(all(type(x) is int and 0 <= x < 152064 for x in ids), "OUTPUT_TOKEN_RANGE")
        require(ids[-1] == EOS_ID and EOS_ID not in ids[:-1], "EOS_TERMINATION")
        require(raw["raw_generated_text"] == raw["text"] + EOS_TEXT, "RAW_EOS_TEXT")
        require(type(raw.get("output_tokens")) is int and raw["output_tokens"] == len(ids), "OUTPUT_TOKEN_COUNT")
        _integer(raw.get("input_tokens"), "INPUT_TOKEN_COUNT", 1)
        if "server_response" in raw:
            server = raw["server_response"]
            require(type(server) is dict, "SERVER_RESPONSE")
            for key in ("output_ids", "input_tokens", "output_tokens", "finish_reason"):
                same(server[key], raw[key], "SERVER_RESPONSE_MISMATCH")
            require(server["raw_text"] == raw["raw_generated_text"], "SERVER_RAW_MISMATCH")
            require(server["temperature"] == raw["temperature"] == 0., "NON_GREEDY_TEMPERATURE")
            _integer(server["max_new_tokens"], "SERVER_BUDGET", 1)
            require(len(ids) <= server["max_new_tokens"], "TOKEN_BUDGET")
        if tokenizer is not None:
            require(tokenizer.eos_token_id == EOS_ID, "TOKENIZER_EOS")
            require(tokenizer.decode(ids, skip_special_tokens=False) == raw["raw_generated_text"], "TOKEN_RAW_DECODE")
            require(tokenizer.decode(ids[:-1], skip_special_tokens=False) == raw["text"], "TOKEN_ACTION_DECODE")
            prompt_ids = tokenizer.apply_chat_template(expected_messages, tokenize=True, return_dict=False, add_generation_prompt=True)
            require(type(prompt_ids) is list and all(type(x) is int for x in prompt_ids), "TOKENIZER_INPUT_IDS")
            require(len(prompt_ids) == raw["input_tokens"], "TOKENIZER_INPUT_COUNT")
            if "server_response" in raw:
                require(raw["server_response"]["prompt_ids_sha256"] == digest(prompt_ids), "PROMPT_TOKEN_HASH")
    else:
        require(tokenizer is None, "NO_TOKEN_EVIDENCE")
    return action, raw, has_tokens


def _preflight(plan, slots, *, check_sources=True):
    require(set(plan) == {"kind", "calls"} and plan["kind"] == "parallel", "PLAN_FIELDS")
    calls = plan["calls"]
    require(type(calls) is list and len(calls) == 3, "EXACT_THREE_READS")
    seen = set()
    for c in calls:
        require(type(c) is dict and set(c) == {"tool", "arguments"}, "CALL_FIELDS")
        require(type(c["tool"]) is str and c["tool"] in READ_TOOLS, "READONLY_ALLOWLIST")
        require(c["tool"] not in seen, "DUPLICATE_TOOL")
        seen.add(c["tool"])
        validate_arguments(c["tool"], c["arguments"], specs=COMMERCE_SPECS)
        if check_sources:
            same(c["arguments"], slots, "UNGROUNDED_ARGUMENT")
    return calls


def _audit_batch(batch, calls, fixture, slots, progress):
    require(batch["status"] == "completed" and batch["preflight_passed"] is True, "BATCH_NOT_COMPLETED")
    require(batch["serial_fallback"] is False and batch["timed_out"] is False, "BATCH_FALLBACK_OR_TIMEOUT")
    require(batch["execution_backend"] == "multiprocessing spawn ProcessPoolExecutor; independent equal JSON fixtures", "BATCH_BACKEND")
    same(batch["calls"], calls, "BATCH_CALLS_MISMATCH")
    require(batch["fixture_sha256"] == digest(fixture), "FIXTURE_HASH")
    require(batch["public_slots_sha256"] == digest(slots), "SLOTS_HASH")
    same(batch["dependency_hashes"], dependency_hashes(), "REPLAY_DEPENDENCY_MISMATCH")
    for key, expected in (("reserved_calls", 3), ("tool_calls_executed_confirmed", 3), ("tool_calls_unconfirmed", 0), ("distinct_worker_pids", 3)):
        require(type(batch[key]) is int and batch[key] == expected, "BATCH_COUNTS")
    same(batch["argument_sources"], [{"tool": c["tool"], "argument": "order_id", "source": "visible.slots.order_id"} for c in calls], "ARGUMENT_SOURCE_TRACE")
    require(batch["business_state_unchanged"] is True, "STATE_CHANGED")
    start, end = _interval(batch)
    rows = batch["results"]
    require(type(rows) is list and len(rows) == 3, "WORKER_COUNT")
    pids, ready, starts, worker_intervals, tool_intervals = [], [], [], [], []
    observations = []
    for index, (c, row) in enumerate(zip(calls, rows)):
        require(type(row["index"]) is int and row["index"] == index, "WORKER_INDEX")
        require(row["status"] == "completed" and row["tool_call_started"] is True, "WORKER_NOT_COMPLETED")
        require(row["tool"] == c["tool"], "WORKER_TOOL")
        same(row["arguments"], c["arguments"], "WORKER_ARGUMENTS")
        pid = _integer(row["pid"], "WORKER_PID", 1)
        pids.append(pid)
        ws, we = _interval(row)
        ts, te = _time(row["tool_started_at"]), _time(row["tool_finished_at"])
        require(start <= ws <= ts <= te <= we <= end, "WORKER_WALL_INTERVAL")
        stamps = [_integer(row[k], "MONOTONIC_TIME", 1) for k in ("worker_started_monotonic_ns", "ready_monotonic_ns", "tool_started_monotonic_ns", "tool_finished_monotonic_ns", "worker_finished_monotonic_ns")]
        require(stamps == sorted(stamps) and stamps[2] < stamps[3], "WORKER_MONOTONIC_ORDER")
        worker_intervals.append((stamps[0], stamps[-1])); tool_intervals.append((stamps[2], stamps[3]))
        ready.append(stamps[1]); starts.append(stamps[2])
        # A new equal initial fixture per read, deliberately serial and not a pool.
        business = CommerceSandbox(deepcopy(fixture), max_calls=1)
        before = digest(business.snapshot())
        require(batch["initial_state_sha256"] == before == row["state_before_sha256"], "INITIAL_STATE_HASH")
        response = business.call(c["tool"], deepcopy(c["arguments"]))
        progress["serial_replay_calls"] += 1
        same(row["response"], response, "FORGED_OBSERVATION")
        require(response["ok"] is True, "READ_TOOL_FAILED")
        same(row["trace"], business.trace, "WORKER_TRACE_MISMATCH")
        require(type(row["calls_used"]) is int and row["calls_used"] == business.calls_used == 1, "WORKER_CALL_COUNT")
        require(row["state_after_sha256"] == digest(business.snapshot()) == before, "FINAL_STATE_HASH")
        require(row["business_state_unchanged"] is True and row["dependencies_unchanged"] is True, "WORKER_CHANGED")
        observations.append({"tool": row["tool"], "arguments": deepcopy(row["arguments"]), "response": deepcopy(row["response"])})
    require(len(set(pids)) == 3, "DUPLICATE_WORKER_PID")
    same(batch["spawned_pids"], sorted(pids), "SPAWNED_PID_MISMATCH")
    cleanup = batch["cleanup"]
    require(type(cleanup["owned_pids"]) is list and all(type(x) is int for x in cleanup["owned_pids"]), "CLEANUP_PIDS")
    same(sorted(cleanup["owned_pids"]), sorted(pids), "CLEANUP_PID_MISMATCH")
    same(cleanup["forced_kill_pids"], [], "FORCED_CLEANUP")
    same(cleanup["pids_alive_after"], [], "LIVE_WORKER_AFTER_CLEANUP")
    require(batch["all_workers_ready_before_first_call"] is True and max(ready) <= min(starts), "BARRIER_ORDER")
    for key, intervals in (("maximum_worker_interval_overlap", worker_intervals), ("maximum_actual_tool_call_overlap", tool_intervals)):
        require(type(batch[key]) is int and batch[key] == _overlap(intervals), "OVERLAP_SUMMARY_MISMATCH")
    same(batch["dependency_hashes"], dependency_hashes(), "DEPENDENCIES_CHANGED_DURING_REPLAY")
    return observations


def replay_parallel(task, record, *, expected_record_sha256=None, tokenizer=None,
                    model_provenance_verified=False):
    """Return verified actual requests/raw targets, never manufacture a success.

    expected_record_sha256 hashes canonical parsed JSON. The caller first binds
    original file bytes to a trusted run/commit. Without that anchor, a coherent
    fabricated record cannot be distinguished from authentic historical evidence.
    tokenizer is dependency-injected and optional; no tokenizer/network is loaded.
    """
    result = {"consistent": False, "success": False, "l1_pass": False, "l2_pass": False,
              "eligible_for_sft": False, "messages": None,
              "assistant_targets": [], "reason_codes": [], "schema_version": "parallel-replay-v2",
              "concurrency_reexecuted": False, "serial_replay_calls": 0,
              "record_anchor_checked": False, "token_decoding_verified": False}
    try:
        require(type(model_provenance_verified) is bool, "MODEL_PROVENANCE_FLAG")
        record_sha = digest(record)
        result["record_canonical_sha256"] = record_sha
        if expected_record_sha256 is not None:
            require(type(expected_record_sha256) is str and record_sha == expected_record_sha256, "RECORD_ANCHOR_MISMATCH")
            result["record_anchor_checked"] = True
        first, public, specs = initial_messages(task, record["schema_version"])
        task_sha = digest(task)
        require(record["status"] in ("completed", "failed"), "RECORD_STATUS")
        require(type(record["final_grounded"]) is bool, "FINAL_GROUNDED_FLAG")
        require(record["source_task_unchanged"] is True and record["source_task_sha256"] == task_sha, "SOURCE_TASK_HASH")
        same(record["task_id"], task["task_id"], "TASK_ID")
        require(record["split"] == task["split"], "TASK_SPLIT")
        require(record["task_variant"] == "parallel_order_shipping_payment", "TASK_VARIANT")
        same(record["public_input"], public, "PUBLIC_INPUT")
        require(record["public_input_sha256"] == digest(public) and record["schema_sha256"] == digest(specs), "PUBLIC_OR_SCHEMA_HASH")
        episode_start, episode_end = _interval(record)
        calls = record["model_calls"]
        require(type(calls) is list and 1 <= len(calls) <= 2, "MODEL_CALL_COUNT")
        # L1 is structure only; no parameter-source or state/facts success claim.
        actions = []
        for call in calls:
            raw = call["raw_engine_response"]
            require(type(raw) is list and len(raw) == 1 and type(raw[0]) is dict, "RAW_ENGINE_SHAPE")
            require(raw[0].get("finish_reason") == "stop", "MODEL_NOT_STOPPED")
            actions.append(strict_action(raw[0].get("text")))
        _preflight(actions[0], public["slots"], check_sources=False)
        if len(actions) == 2:
            require(set(actions[1]) == {"kind", "facts"} and actions[1]["kind"] == "final"
                    and type(actions[1]["facts"]) is dict and set(actions[1]["facts"]) == set(FINAL_FIELDS), "FINAL_FIELDS")
        result["l1_pass"] = True
        require(record["status"] == "completed" and record["final_grounded"] is True, "RECORDED_FAILURE_NOT_EXPORTABLE")
        require(len(calls) == 2, "EXACT_TWO_MODEL_CALLS")
        plan, first_raw, first_tokens = _model_call(calls[0], "parallel_plan", first, tokenizer)
        planned = _preflight(plan, public["slots"])
        observations = _audit_batch(record["batch"], planned, task["private"]["fixture"], public["slots"], result)
        second = deepcopy(first) + [
            {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)},
            {"role": "user", "content": json.dumps({"kind": "actual_read_observations", "observations": observations,
             "instruction": "现在输出kind=final和十字段facts，所有值逐一来自以上实际工具响应。"}, ensure_ascii=False)}]
        final, second_raw, second_tokens = _model_call(calls[1], "grounded_final", second, tokenizer)
        require(first_tokens == second_tokens, "MIXED_TOKEN_EVIDENCE")
        require(set(final) == {"kind", "facts"} and final["kind"] == "final"
                and type(final["facts"]) is dict and set(final["facts"]) == set(FINAL_FIELDS), "FINAL_FIELDS")
        by_tool = {r["tool"]: r["response"]["data"] for r in observations}
        order, shipping, payment = [by_tool[k] for k in READ_TOOLS]
        facts = {**{k: order[k] for k in ("order_id", "sku", "quantity", "status")},
                 **{k: shipping[k] for k in ("shipping_status", "tracking_id")},
                 **{k: payment[k] for k in ("captured_cents", "refunded_cents", "balance_cents", "currency")}}
        same(final["facts"], facts, "UNGROUNDED_FINAL_FACTS")
        same(record["final"], final, "RECORDED_FINAL_MISMATCH")
        s0, e0 = _interval(calls[0]); sb, eb = _interval(record["batch"]); s1, e1 = _interval(calls[1])
        require(episode_start <= s0 <= e0 <= sb <= eb <= s1 <= e1 <= episode_end, "EPISODE_EVENT_ORDER")
        require(digest(task) == task_sha and digest(record) == record_sha, "REPLAY_MUTATED_INPUT")
        result.update(consistent=True, success=True, l2_pass=True, task_id=task["task_id"], split=task["split"],
                      source_task_sha256=task_sha, facts=facts,
                      messages=deepcopy(calls[1]["messages"]) + [{"role": "assistant", "content": second_raw["text"]}],
                      canonicalized_first_assistant=(first_raw["text"] != calls[1]["messages"][2]["content"]),
                      token_evidence_present=first_tokens and second_tokens,
                      token_decoding_verified=tokenizer is not None and first_tokens and second_tokens)
        result["model_provenance_verified_by_caller"] = model_provenance_verified
        result["eligible_for_sft"] = (model_provenance_verified and result["record_anchor_checked"]
                                      and result["token_decoding_verified"])
        if result["eligible_for_sft"]:
            for index, raw in enumerate((first_raw, second_raw)):
                result["assistant_targets"].append({"turn_index": index, "phase": calls[index]["phase"],
                     "messages": deepcopy(calls[index]["messages"]), "messages_sha256": calls[index]["messages_sha256"],
                     "raw_response": raw["text"], "finish_reason": raw["finish_reason"],
                     "raw_engine_response_sha256": digest(calls[index]["raw_engine_response"]),
                     "supervise_last_only": True})
        else:
            result["export_blockers"] = [name for name, passed in (
                ("CALLER_MODEL_PROVENANCE_REQUIRED", model_provenance_verified),
                ("TRUSTED_RECORD_ANCHOR_REQUIRED", result["record_anchor_checked"]),
                ("REAL_TOKENIZER_DECODE_REQUIRED", result["token_decoding_verified"])) if not passed]
        result["limitations"] = ["Serial replay validates observations, not a new concurrent run.",
            "PID/time consistency cannot authenticate a wholly fabricated history without the external trusted record anchor.",
            "Linear messages contain the actual canonicalized plan context; only assistant_targets are exact per-call raw supervision.",
            "Model provenance, final token encoding, L3 dedup/Judge and split-safe acceptance are caller gates."]
    except ReplayError as exc:
        result["reason_codes"] = [exc.code]
    except errors.ToolError:
        result["reason_codes"] = ["TOOL_SCHEMA_OR_FIXTURE"]
    except (KeyError, TypeError, ValueError, OverflowError, UnicodeError, RecursionError):
        result["reason_codes"] = ["MALFORMED_RECORD_OR_TASK"]
    return result
