"""Actual sandbox trajectories from an explicitly scripted, non-LLM policy.

The harness owns fixtures/faults/fixed user replies. The policy receives only a
public view and callbacks, never an expected goal, family, split or hidden state.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from .sandbox import Sandbox
from .tasks import digest, public_view, validate_task


def _final(outcome: str, text: str, facts: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "kind": "final", "outcome": outcome,
            "text": text, "facts": deepcopy(facts)}


def _run_policy(visible: dict[str, Any],
                call_tool: Callable[[str, dict[str, Any]], dict[str, Any]],
                ask_user: Callable[[list[str], str], dict[str, Any] | None],
                *, retry_limit: int) -> dict[str, Any]:
    """Deterministic policy; this interface cannot receive private task goals."""
    def invoke(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = call_tool(tool, deepcopy(arguments))
        for _ in range(retry_limit):
            if result["ok"]:
                break
            code = result["error"]["code"]
            retryable = code in {"TOOL_TIMEOUT", "TOOL_UNAVAILABLE"}
            # This simulator rolls INTERNAL_ERROR back before any commit.
            # Retrying it is an explicit local contract, not an assumption about
            # arbitrary remote services. EXECUTION_UNKNOWN preserves the exact
            # same apply payload/idempotency key and retrieves the committed result.
            retryable = retryable or (tool == "apply_change" and code in {"INTERNAL_ERROR", "EXECUTION_UNKNOWN"})
            if not retryable:
                break
            result = call_tool(tool, deepcopy(arguments))
        return result

    def failed(result: dict[str, Any]) -> dict[str, Any]:
        return _final("failed", "工具调用未能确认完成。", {"error_code": result["error"]["code"]})

    intent = visible["intent"]
    if intent == "unsupported":
        return _final("refused", "现有工具不支持该操作，未执行变更。", {})
    slots = deepcopy(visible["slots"])
    required = ["order_id"] if intent == "lookup" else ["order_id", "target_sku", "quantity"]
    missing = [key for key in required if key not in slots]
    if missing:
        reply = ask_user(missing, "请补充必要信息：" + "、".join(missing) + "。")
        if reply is not None:
            # The callback returns only the answer to this clarification. No
            # expected values are inferred from fixture IDs or hidden goals.
            slots.update(reply)
        missing = [key for key in required if key not in slots]
        if missing:
            return _final("clarify", "等待用户补充必要信息。", {"missing_slots": missing})
    if intent == "clarify":
        return _final("clarify", "本请求仅完成信息澄清，未执行变更。", {"missing_slots": []})

    order = invoke("get_order", {"order_id": slots["order_id"]})
    if not order["ok"]:
        return failed(order)
    if intent == "lookup":
        return _final("reported", "已查询当前订单。", order["data"])
    policy = invoke("get_policy", {"order_id": slots["order_id"]})
    if not policy["ok"]:
        return failed(policy)
    if not policy["data"]["eligible"]:
        # A policy rejection is derived from an actual successful observation;
        # no fabricated tool error response is inserted into the trajectory.
        return _final("rejected", "订单当前状态不允许换货。", {"error_code": "ORDER_NOT_CHANGEABLE"})
    stock = invoke("check_inventory", {"sku": slots["target_sku"], "quantity": slots["quantity"]})
    if not stock["ok"]:
        return failed(stock)
    if not stock["data"]["sufficient"]:
        return _final("rejected", "目标商品库存不足，未执行换货。", {"error_code": "OUT_OF_STOCK"})
    quote = invoke("quote_change", {"order_id": slots["order_id"],
                                   "target_sku": slots["target_sku"], "quantity": slots["quantity"]})
    if not quote["ok"]:
        return failed(quote)
    changed = invoke("apply_change", {"order_id": slots["order_id"],
                                      "quote_id": quote["data"]["quote_id"],
                                      "idempotency_key": visible["idempotency_key"]})
    if not changed["ok"]:
        return failed(changed)
    verified = invoke("get_change", {"change_id": changed["data"]["change_id"]})
    if not verified["ok"]:
        return failed(verified)
    fields = ("order_id", "target_sku", "quantity", "change_id", "payable_cents", "refund_cents", "order_version")
    return _final("completed", "已查询并确认换货记录。", {key: verified["data"][key] for key in fields})


def generate_trajectory(task: dict[str, Any], strategy: str = "reference") -> dict[str, Any]:
    """Run one independent simulated session and return its observed transcript."""
    if type(strategy) is not str or strategy not in {"reference", "no_retry"}:
        raise ValueError("strategy must be reference or no_retry")
    validate_task(task)
    private = task["private"]
    sandbox = Sandbox(private["fixture"], max_calls=private["max_calls"])
    for fault in private["faults"]:
        sandbox.inject_fault(fault["tool"], fault["kind"], times=fault["times"])
    replies = deepcopy(private["user_replies"])
    events: list[dict[str, Any]] = []

    def append(event: dict[str, Any]) -> None:
        if len(events) >= private["max_events"]:
            raise ValueError("trajectory exceeds max_events")
        events.append(deepcopy(event))

    def call_tool(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if len(events) + 3 > private["max_events"]:
            raise ValueError("insufficient event budget for call, response and final")
        append({"role": "assistant", "kind": "tool_call", "tool": tool, "arguments": arguments})
        response = sandbox.call(tool, arguments)
        append({"role": "tool", "tool": tool, "response": response})
        return deepcopy(response)

    def ask_user(requested_slots: list[str], text: str) -> dict[str, Any] | None:
        append({"role": "assistant", "kind": "clarify", "requested_slots": requested_slots, "text": text})
        for index, reply in enumerate(replies):
            if set(reply["requested_slots"]) == set(requested_slots):
                replies.pop(index)
                append({"role": "user", "text": reply["text"], "slots": reply["slots"]})
                return deepcopy(reply["slots"])
        return None

    final = _run_policy(public_view(task), call_tool, ask_user,
                        retry_limit=private["max_retries"] if strategy == "reference" else 0)
    append(final)
    producer = "scripted_reference" if strategy == "reference" else "scripted_no_retry"
    return {"schema_version": 1,
            "trajectory_id": "TRAJ-" + digest([task["task_id"], producer])[:24],
            "task_id": task["task_id"], "producer": producer, "events": events,
            "final_state_sha256": digest(sandbox.snapshot())}
