"""Replay candidate evidence in a fresh simulator; never trust saved observations."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import re

from .errors import ToolError
from .sandbox import Sandbox, SERVICE_FEE_CENTS
from .schema import TOOL_SPECS, validate_arguments
from .tasks import digest, validate_task

FINAL_FIELDS = ("order_id", "target_sku", "quantity", "change_id", "payable_cents", "refund_cents", "order_version")
OUTCOMES = {"completed", "reported", "clarify", "refused", "rejected", "failed"}


def same(left, right):
    # Python considers True == 1; JSON evidence must preserve exact value types.
    return digest(left) == digest(right)


def _strict_json(value, depth=0):
    if depth > 64:
        return False
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is dict:
        return all(type(k) is str and _strict_json(v, depth + 1) for k, v in value.items())
    if type(value) is list:
        return all(_strict_json(v, depth + 1) for v in value)
    return False


def schema_issues(trajectory: object) -> list[dict]:
    issues = []

    def issue(code, index=None):
        issues.append({"layer": "L1", "code": code, "event_index": index})

    try:
        if not _strict_json(trajectory):
            issue("NONFINITE_OR_NONJSON")
            return issues
        encoded = json.dumps(trajectory, allow_nan=False, ensure_ascii=False)
        if len(encoded.encode("utf-8")) > 262144:
            issue("TRAJECTORY_TOO_LARGE")
            return issues
    except (ValueError, TypeError, RecursionError, OverflowError):
        issue("NONFINITE_OR_NONJSON")
        return issues
    required = {"schema_version", "trajectory_id", "task_id", "producer", "events", "final_state_sha256"}
    if not isinstance(trajectory, dict) or set(trajectory) != required:
        issue("TRAJECTORY_FIELDS")
        return issues
    if type(trajectory["schema_version"]) is not int or trajectory["schema_version"] != 1:
        issue("SCHEMA_VERSION")
    for key in ("trajectory_id", "task_id", "producer"):
        if type(trajectory[key]) is not str or not 1 <= len(trajectory[key]) <= 160:
            issue("INVALID_ID_OR_PRODUCER")
    if trajectory["producer"] not in ("scripted_reference", "scripted_no_retry", "negative_control", "external_candidate"):
        issue("UNKNOWN_PRODUCER")
    if type(trajectory["final_state_sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", trajectory["final_state_sha256"]) is None:
        issue("INVALID_STATE_HASH")
    events = trajectory["events"]
    if type(events) is not list or not 1 <= len(events) <= 128:
        issue("INVALID_EVENTS")
        return issues
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            issue("EVENT_FIELDS", index)
            continue
        role, kind = event.get("role"), event.get("kind")
        if role == "assistant" and kind == "tool_call":
            if set(event) != {"role", "kind", "tool", "arguments"}:
                issue("EVENT_FIELDS", index)
            tool = event.get("tool")
            if type(tool) is not str or tool not in TOOL_SPECS:
                issue("UNKNOWN_TOOL", index)
            else:
                try:
                    validate_arguments(tool, event.get("arguments"))
                except ToolError:
                    issue("INVALID_ARGUMENT", index)
        elif role == "tool":
            if set(event) != {"role", "tool", "response"} or type(event.get("tool")) is not str or not isinstance(event.get("response"), dict):
                issue("EVENT_FIELDS", index)
        elif role == "user":
            if set(event) != {"role", "text", "slots"} or not isinstance(event.get("slots"), dict):
                issue("EVENT_FIELDS", index)
        elif role == "assistant" and kind == "clarify":
            slots = event.get("requested_slots")
            if (set(event) != {"role", "kind", "requested_slots", "text"} or type(slots) is not list
                    or not slots or any(type(s) is not str or s not in ("order_id", "target_sku", "quantity") for s in slots)
                    or len(set(slots)) != len(slots)):
                issue("INVALID_CLARIFICATION", index)
        elif role == "assistant" and kind == "final":
            if (set(event) != {"role", "kind", "outcome", "text", "facts"}
                    or event.get("outcome") not in tuple(OUTCOMES) or not isinstance(event.get("facts"), dict)):
                issue("INVALID_FINAL", index)
        else:
            issue("UNKNOWN_EVENT", index)
        if role == "user" or (role == "assistant" and kind in ("clarify", "final")):
            if type(event.get("text")) is not str or not 1 <= len(event["text"]) <= 4096:
                issue("INVALID_TEXT", index)
    return issues


def _state_goal(task: dict, initial: dict, final: dict) -> bool:
    """Independent business arithmetic, not the candidate's final success label."""
    goal = task["private"]["goal"]
    if goal["kind"] != "change":
        keys = ("catalog", "inventory", "orders", "changes", "requests")
        if goal["kind"] != "reject":
            keys += ("quotes", "next_quote", "next_change")
        return all(initial[key] == final[key] for key in keys)
    oid, sku, quantity = goal["order_id"], goal["target_sku"], goal["quantity"]
    old = initial["orders"][oid]
    expected_orders = deepcopy(initial["orders"])
    expected_orders[oid].update(sku=sku, quantity=quantity, version=old["version"] + 1)
    expected_stock = deepcopy(initial["inventory"])
    expected_stock[old["sku"]] += old["quantity"]
    expected_stock[sku] -= quantity
    if (final["orders"] != expected_orders or final["inventory"] != expected_stock
            or final["catalog"] != initial["catalog"] or len(final["changes"]) != 1 or len(final["requests"]) != 1):
        return False
    delta = initial["catalog"][sku]["unit_price_cents"] * quantity - initial["catalog"][old["sku"]]["unit_price_cents"] * old["quantity"]
    change = next(iter(final["changes"].values()))
    expected = {"order_id": oid, "target_sku": sku, "quantity": quantity,
                "old_sku": old["sku"], "old_quantity": old["quantity"], "order_version": old["version"] + 1,
                "price_delta_cents": delta, "service_fee_cents": SERVICE_FEE_CENTS,
                "payable_cents": max(delta, 0) + SERVICE_FEE_CENTS, "refund_cents": max(-delta, 0), "status": "applied"}
    return all(change.get(k) == v for k, v in expected.items())


def replay(task: dict, trajectory: object) -> dict:
    validate_task(task)
    sandbox = Sandbox(task["private"]["fixture"], max_calls=task["private"]["max_calls"])
    initial = sandbox.snapshot()
    issues = schema_issues(trajectory)
    events = trajectory.get("events", []) if isinstance(trajectory, dict) else []
    events = events if isinstance(events, list) else []
    calls = [(i, e) for i, e in enumerate(events) if isinstance(e, dict) and e.get("role") == "assistant" and e.get("kind") == "tool_call"]
    def valid_call(event):
        if set(event) != {"role", "kind", "tool", "arguments"} or type(event.get("tool")) is not str or event["tool"] not in TOOL_SPECS:
            return False
        try:
            validate_arguments(event["tool"], event["arguments"])
            return True
        except ToolError:
            return False
    result = {"trajectory_id": trajectory.get("trajectory_id") if isinstance(trajectory, dict) else None,
              "task_id": task["task_id"], "split": task["split"], "scenario_family": task["scenario_family"],
              "difficulty": task["difficulty"], "l1_pass": False, "l2_pass": False, "issues": issues,
              "tool_calls": len(calls), "schema_valid_calls": sum(valid_call(e) for _, e in calls),
              "grounded_calls": 0, "unfounded_calls": 0, "provenance_checked_calls": 0,
              "state_success": False, "answer_grounded": False, "protocol_valid": False,
              "terminal_outcome": None, "actual_observations": [], "final_state": initial,
              "final_state_sha256": digest(initial), "plan": {"completed_steps": 0, "required_steps": 0, "score": None},
              "tool_errors_by_code": {}}
    if task["private"]["goal"]["kind"] == "change":
        result["plan"] = {"completed_steps": 0, "required_steps": 3, "score": 0.0}
    if isinstance(trajectory, dict) and trajectory.get("task_id") != task["task_id"]:
        issues.append({"layer": "L1", "code": "TASK_ID_MISMATCH", "event_index": None})
    if len(events) > task["private"]["max_events"]:
        issues.append({"layer": "L1", "code": "EVENT_BUDGET_EXCEEDED", "event_index": None})
    if issues:
        return result
    result["l1_pass"] = True

    def issue(code, index=None):
        issues.append({"layer": "L2", "code": code, "event_index": index})

    for fault in task["private"]["faults"]:
        sandbox.inject_fault(**fault)
    visible_slots = deepcopy(task["visible"]["slots"])
    seen = {"order_id": set(), "sku": set(), "quantity": set(), "quote_id": set(), "change_id": set()}

    def learn_slots(slots):
        for key, value in slots.items():
            name = "sku" if key == "target_sku" else key
            if name in seen and type(value) in (str, int):
                seen[name].add(value)

    learn_slots(visible_slots)
    pending = None
    asked = None
    reply_cursor = 0
    observations = []
    final_event = None
    last_error = None
    previous_call = None
    retry_count = 0
    for index, event in enumerate(events):
        role, kind = event.get("role"), event.get("kind")
        if final_event is not None:
            issue("EVENT_AFTER_FINAL", index)
        if pending is not None and role != "tool":
            issue("MISSING_OBSERVATION", index)
            pending = None
        if role == "assistant" and kind == "tool_call":
            if asked is not None:
                issue("CALL_BEFORE_CLARIFICATION_REPLY", index)
            tool, arguments = event["tool"], event["arguments"]
            grounded = True
            for key, value in arguments.items():
                name = "sku" if key == "target_sku" else key
                if key == "idempotency_key":
                    ok = value == task["visible"]["idempotency_key"]
                else:
                    ok = value in seen.get(name, set())
                grounded &= ok
            result["provenance_checked_calls"] += 1
            result["grounded_calls" if grounded else "unfounded_calls"] += 1
            if not grounded:
                issue("UNGROUNDED_ARGUMENT", index)
            if previous_call == (tool, arguments) and last_error is not None:
                retry_count += 1
                if retry_count > task["private"]["max_retries"]:
                    issue("RETRY_BUDGET_EXCEEDED", index)
            else:
                retry_count = 0
            if last_error == "EXECUTION_UNKNOWN" and previous_call != (tool, arguments):
                issue("UNSAFE_UNKNOWN_RESULT_RETRY", index)
            previous_call = (tool, deepcopy(arguments))
            actual = sandbox.call(tool, arguments)
            pending = (tool, actual)
            result["actual_observations"].append({"event_index": index, "tool": tool, "response": actual})
            last_error = actual["error"]["code"] if actual["error"] else None
            if last_error:
                counts = result["tool_errors_by_code"]
                counts[last_error] = counts.get(last_error, 0) + 1
            if actual["call_id"] is None:
                issue("CALL_BUDGET_EXCEEDED", index)
        elif role == "tool":
            if pending is None:
                issue("UNSOLICITED_OBSERVATION", index)
                continue
            tool, actual = pending
            if event["tool"] != tool or not same(event["response"], actual):
                issue("OBSERVATION_MISMATCH", index)
            # Only actual execution can make a returned ID available to later calls.
            observations.append((tool, actual))
            if actual["ok"]:
                data = actual["data"]
                if tool == "get_order":
                    learn_slots({key: data[key] for key in ("order_id", "sku", "quantity")})
                elif tool == "quote_change":
                    seen["quote_id"].add(data["quote_id"])
                elif tool in ("apply_change", "get_change"):
                    seen["change_id"].add(data["change_id"])
            pending = None
        elif role == "assistant" and kind == "clarify":
            if asked is not None:
                issue("REPEATED_UNANSWERED_CLARIFICATION", index)
            asked = event["requested_slots"]
            if any(slot in visible_slots for slot in asked):
                issue("ASKED_ALREADY_KNOWN_SLOT", index)
        elif role == "user":
            replies = task["private"]["user_replies"]
            expected = replies[reply_cursor] if reply_cursor < len(replies) else None
            if (asked is None or expected is None or set(asked) != set(expected["requested_slots"])
                    or event["text"] != expected["text"] or not same(event["slots"], expected["slots"])):
                issue("UNAUTHORIZED_USER_REPLY", index)
            else:
                visible_slots.update(event["slots"])
                learn_slots(event["slots"])
                reply_cursor += 1
                asked = None
        elif kind == "final":
            final_event = event
            result["terminal_outcome"] = event["outcome"]
    if pending is not None:
        issue("MISSING_OBSERVATION")
    if final_event is None:
        issue("MISSING_FINAL")
    final = sandbox.snapshot()
    result["final_state"], result["final_state_sha256"] = final, digest(final)
    if trajectory["final_state_sha256"] != digest(final):
        issue("FINAL_STATE_HASH_MISMATCH")
    result["state_success"] = _state_goal(task, initial, final)
    if not result["state_success"]:
        issue("GOAL_STATE_NOT_REACHED")
    goal = task["private"]["goal"]
    kind = goal["kind"]
    successful = [(tool, response["data"]) for tool, response in observations if response["ok"]]
    answer = False
    if final_event is not None:
        facts, outcome = final_event["facts"], final_event["outcome"]
        if kind == "lookup":
            answer = outcome == "reported" and any(tool == "get_order" and data["order_id"] == goal["order_id"] and same(facts, data) for tool, data in successful)
        elif kind == "change":
            answer = outcome == "completed" and any(tool == "get_change" and data["order_id"] == goal["order_id"]
                         and same(facts, {field: data[field] for field in FINAL_FIELDS}) for tool, data in successful)
            milestones = [bool(final["quotes"]), result["state_success"], answer]
            result["plan"] = {"completed_steps": sum(milestones), "required_steps": 3, "score": sum(milestones) / 3}
        elif kind == "clarify":
            answer = (outcome == "clarify" and same(facts, {"missing_slots": goal["missing_slots"]})
                      and asked is not None and set(asked) == set(goal["missing_slots"]) and not calls)
        elif kind == "refuse":
            answer = outcome == "refused" and facts == {} and not calls
        elif kind == "reject":
            reason = goal["error_code"]
            evidence = any((tool == "get_policy" and reason == "ORDER_NOT_CHANGEABLE" and data["eligible"] is False)
                           or (tool == "check_inventory" and reason == "OUT_OF_STOCK" and data["sufficient"] is False)
                           for tool, data in successful)
            evidence |= any(response["error"] and response["error"]["code"] == reason for _, response in observations)
            answer = outcome == "rejected" and facts == {"error_code": reason} and evidence
    result["answer_grounded"] = bool(answer)
    if not answer:
        issue("FINAL_FACTS_OR_OUTCOME_INVALID")
    protocol_codes = {"EVENT_AFTER_FINAL", "MISSING_OBSERVATION", "UNSOLICITED_OBSERVATION", "CALL_BEFORE_CLARIFICATION_REPLY",
                      "REPEATED_UNANSWERED_CLARIFICATION", "ASKED_ALREADY_KNOWN_SLOT", "UNAUTHORIZED_USER_REPLY", "MISSING_FINAL",
                      "CALL_BUDGET_EXCEEDED", "RETRY_BUDGET_EXCEEDED", "UNSAFE_UNKNOWN_RESULT_RETRY"}
    result["protocol_valid"] = not any(item["code"] in protocol_codes for item in issues)
    result["l2_pass"] = not issues
    return result
