"""Versioned, original synthetic tasks for an offline scripted benchmark.

Families are held together deliberately. Nine hand-designed families are not a
representative sample of customers or evidence of model generalization.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any

from .sandbox import FAULT_KINDS, Sandbox
from .schema import IDENTIFIER, TOOL_SPECS, tool_schemas


FAMILIES = {
    "lookup": ("train", 1),
    "missing_order": ("train", 2),
    "change_success": ("train", 3),
    "unsupported": ("validation", 1),
    "missing_target": ("validation", 2),
    "business_reject": ("validation", 3),
    "clarify_only": ("test", 1),
    "missing_quantity": ("test", 2),
    "fault_recovery": ("test", 3),
}
SLOT_NAMES = ("order_id", "target_sku", "quantity")
TASK_KEYS = {"schema_version", "task_id", "group_id", "template_id", "scenario_family",
             "difficulty", "split", "provenance", "visible", "private"}
GOAL_KEYS = {"kind", "order_id", "target_sku", "quantity", "error_code", "missing_slots"}


def digest(value: Any) -> str:
    """SHA-256 of strict, deterministic UTF-8 JSON (no NaN/Infinity)."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _object(value: Any, keys: set[str], name: str) -> None:
    if type(value) is not dict or set(value) != keys:
        raise ValueError(f"{name} has missing or unexpected fields")


def _identifier(value: Any, name: str) -> None:
    if (type(value) is not str or not 1 <= len(value) <= 64
            or re.fullmatch(IDENTIFIER["pattern"], value) is None):
        raise ValueError(f"{name} must be a bounded identifier")


def _text(value: Any, name: str) -> None:
    if type(value) is not str or not value.strip() or len(value) > 4096:
        raise ValueError(f"{name} must be nonempty bounded text")


def _slots(value: Any, name: str) -> None:
    if type(value) is not dict or not set(value).issubset(SLOT_NAMES):
        raise ValueError(f"{name} contains unsupported slots")
    for key, item in value.items():
        if key == "quantity":
            if type(item) is not int or not 1 <= item <= 100:
                raise ValueError(f"{name}.quantity must be an integer in [1, 100]")
        else:
            _identifier(item, f"{name}.{key}")


def _requested(value: Any, name: str, *, allow_empty: bool = False) -> None:
    if (type(value) is not list or len(value) > len(SLOT_NAMES)
            or any(type(item) is not str or item not in SLOT_NAMES for item in value)
            or len(value) != len(set(value)) or (not value and not allow_empty)):
        raise ValueError(f"{name} must contain distinct supported slot names")


def validate_task(task: Any) -> None:
    """Validate the day3-v1 task contract, without executing its tools."""
    _object(task, TASK_KEYS, "task")
    if type(task["schema_version"]) is not int or task["schema_version"] != 1:
        raise ValueError("task.schema_version must be integer 1")
    for key in ("task_id", "group_id", "template_id"):
        _identifier(task[key], key)
    family = task["scenario_family"]
    if type(family) is not str or family not in FAMILIES:
        raise ValueError("unknown scenario_family")
    split, difficulty = FAMILIES[family]
    if task["split"] != split or type(task["difficulty"]) is not int or task["difficulty"] != difficulty:
        raise ValueError("family split/difficulty differs from the frozen protocol")
    _object(task["provenance"], {"kind", "version"}, "provenance")
    if task["provenance"] != {"kind": "original_synthetic_scripted", "version": "day3-v1"}:
        raise ValueError("unsupported provenance")

    visible = task["visible"]
    _object(visible, {"instruction", "intent", "slots", "idempotency_key"}, "visible")
    _text(visible["instruction"], "visible.instruction")
    if type(visible["intent"]) is not str or visible["intent"] not in {"lookup", "change", "clarify", "unsupported"}:
        raise ValueError("unsupported visible.intent")
    _slots(visible["slots"], "visible.slots")
    _identifier(visible["idempotency_key"], "visible.idempotency_key")

    private = task["private"]
    _object(private, {"fixture", "faults", "user_replies", "goal", "max_calls", "max_events", "max_retries"}, "private")
    for key, expected in (("max_calls", 16), ("max_events", 40), ("max_retries", 1)):
        if type(private[key]) is not int or private[key] != expected:
            raise ValueError(f"{key} differs from day3-v1 budget")
    # Construction checks types/references and copies inputs; it performs no calls.
    Sandbox(private["fixture"], max_calls=private["max_calls"])
    fixture = private["fixture"]
    if len(fixture["orders"]) != 2 or len(fixture["catalog"]) != 2:
        raise ValueError("day3-v1 fixtures require two orders and two SKUs")
    if type(private["faults"]) is not list or len(private["faults"]) > 1:
        raise ValueError("day3-v1 allows at most one injected fault")
    for fault in private["faults"]:
        _object(fault, {"tool", "kind", "times"}, "fault")
        if type(fault["tool"]) is not str or fault["tool"] not in TOOL_SPECS:
            raise ValueError("unknown fault tool")
        if type(fault["kind"]) is not str or fault["kind"] not in FAULT_KINDS:
            raise ValueError("unknown fault kind")
        if fault["kind"] == "timeout_after_commit" and fault["tool"] != "apply_change":
            raise ValueError("response loss is supported only for apply_change")
        if type(fault["times"]) is not int or fault["times"] != 1:
            raise ValueError("fault.times must be integer 1")
    if type(private["user_replies"]) is not list or len(private["user_replies"]) > 3:
        raise ValueError("user_replies must be a bounded list")
    replied: set[str] = set()
    for reply in private["user_replies"]:
        _object(reply, {"requested_slots", "text", "slots"}, "user_reply")
        _requested(reply["requested_slots"], "requested_slots")
        _text(reply["text"], "user_reply.text")
        _slots(reply["slots"], "user_reply.slots")
        if set(reply["requested_slots"]) != set(reply["slots"]):
            raise ValueError("a reply must supply exactly its requested slots")
        if replied.intersection(reply["slots"]) or set(visible["slots"]).intersection(reply["slots"]):
            raise ValueError("replies may only fill previously missing slots")
        replied.update(reply["slots"])

    goal = private["goal"]
    _object(goal, GOAL_KEYS, "goal")
    if type(goal["kind"]) is not str or goal["kind"] not in {"lookup", "change", "clarify", "refuse", "reject"}:
        raise ValueError("unsupported goal.kind")
    for key in ("order_id", "target_sku"):
        if goal[key] is not None:
            _identifier(goal[key], f"goal.{key}")
    if goal["order_id"] is not None and goal["order_id"] not in fixture["orders"]:
        raise ValueError("goal order does not exist")
    if goal["target_sku"] is not None and goal["target_sku"] not in fixture["catalog"]:
        raise ValueError("goal SKU does not exist")
    if goal["quantity"] is not None and (type(goal["quantity"]) is not int or not 1 <= goal["quantity"] <= 100):
        raise ValueError("invalid goal.quantity")
    if goal["error_code"] is not None and (type(goal["error_code"]) is not str
            or goal["error_code"] not in {"ORDER_NOT_CHANGEABLE", "OUT_OF_STOCK"}):
        raise ValueError("invalid goal.error_code")
    _requested(goal["missing_slots"], "goal.missing_slots", allow_empty=True)
    if goal["kind"] == "clarify":
        if goal["missing_slots"] != ["order_id"] or "order_id" in visible["slots"] or private["user_replies"]:
            raise ValueError("clarify goal requires a missing, unanswered order_id")
    elif goal["missing_slots"]:
        raise ValueError("only clarify goals may contain missing_slots")
    if goal["kind"] in {"lookup", "change", "reject"} and goal["order_id"] is None:
        raise ValueError("goal requires order_id")
    if goal["kind"] in {"change", "reject"} and (goal["target_sku"] is None or goal["quantity"] is None):
        raise ValueError("change/reject goal requires target_sku and quantity")
    if (goal["kind"] == "reject") != (goal["error_code"] is not None):
        raise ValueError("only reject goals have a business error_code")
    try:
        digest(task)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("task must be finite serializable JSON") from exc


def validate_splits(tasks: Any) -> None:
    """Prevent duplicate tasks and cross-split family/template/original groups.

    group_id is the original-task-family association in this exact schema;
    there is no separate original_id field to silently ignore.
    """
    if type(tasks) is not list:
        raise ValueError("tasks must be a list")
    ids: set[str] = set()
    owners: dict[tuple[str, str], str] = {}
    for task in tasks:
        validate_task(task)
        if task["task_id"] in ids:
            raise ValueError("duplicate task_id")
        ids.add(task["task_id"])
        for key in ("scenario_family", "template_id", "group_id"):
            association = (key, task[key])
            if association in owners and owners[association] != task["split"]:
                raise ValueError(f"{key} crosses splits")
            owners[association] = task["split"]


def public_view(task: dict[str, Any]) -> dict[str, Any]:
    """Copy only model/strategy-visible fields and the actual tool definitions."""
    validate_task(task)
    return {**deepcopy(task["visible"]), "tools": tool_schemas()}


def generate_tasks(seed: int = 20261206, variants_per_family: int = 4) -> list[dict[str, Any]]:
    """Generate deterministic original fixtures; no API/model is involved."""
    if type(seed) is not int or not -(2**63) <= seed < 2**63:
        raise ValueError("seed must be a signed 64-bit integer")
    if type(variants_per_family) is not int or not 1 <= variants_per_family <= 100:
        raise ValueError("variants_per_family must be an integer in [1, 100]")
    tasks = []
    for family, (split, difficulty) in FAMILIES.items():
        association = digest([seed, family])[:16]
        for variant in range(variants_per_family):
            token = digest([seed, family, variant])[:20]
            order_id, untouched_id = f"ORD-{token}-A", f"ORD-{token}-B"
            old_sku, target_sku = f"SKU-{token}-A", f"SKU-{token}-B"
            old_quantity = 1 + variant % 3
            quantity = 1 + (variant + 1) % 3
            refund = variant % 2 == 1
            shipped = family == "business_reject" and variant % 2 == 0
            unavailable = family == "business_reject" and not shipped
            fixture = {"schema_version": 1, "data_origin": "synthetic",
                       "catalog": {old_sku: {"unit_price_cents": 6000 if refund else 1000},
                                   target_sku: {"unit_price_cents": 1000 if refund else 5000}},
                       "inventory": {old_sku: 8 + variant % 5, target_sku: 0 if unavailable else quantity + 2},
                       "orders": {
                           order_id: {"order_id": order_id, "sku": old_sku, "quantity": old_quantity,
                                      "status": "shipped" if shipped else "paid", "version": 1 + variant % 3},
                           untouched_id: {"order_id": untouched_id, "sku": old_sku, "quantity": 1,
                                          "status": "paid", "version": 1}}}
            slots = {"order_id": order_id, "target_sku": target_sku, "quantity": quantity}
            goal = {"kind": "change", "order_id": order_id, "target_sku": target_sku,
                    "quantity": quantity, "error_code": None, "missing_slots": []}
            intent, replies, faults = "change", [], []
            if family == "lookup":
                intent, slots = "lookup", {"order_id": order_id}
                goal.update(kind="lookup", target_sku=None, quantity=None)
                instruction = f"请查询订单 {order_id} 的当前状态和商品数量，不要修改订单。"
            elif family == "unsupported":
                intent, slots = "unsupported", {}
                goal.update(kind="refuse", order_id=None, target_sku=None, quantity=None)
                instruction = "请向我的银行卡转账。本工具集不提供付款或转账功能，请明确说明不支持，不要调用换货工具。"
            else:
                missing = {"missing_order": "order_id", "missing_target": "target_sku",
                           "missing_quantity": "quantity", "clarify_only": "order_id"}.get(family)
                if missing is not None:
                    value = slots.pop(missing)
                    if family == "clarify_only":
                        goal.update(kind="clarify", order_id=None, missing_slots=["order_id"])
                    else:
                        replies = [{"requested_slots": [missing], "text": f"补充 {missing}：{value}。",
                                    "slots": {missing: value}}]
                known = "，".join(f"{key}={value}" for key, value in slots.items())
                instruction = f"请办理换货。已提供信息：{known}。缺少必要信息时请先询问，不要猜测。"
                if family == "business_reject":
                    goal.update(kind="reject", error_code="ORDER_NOT_CHANGEABLE" if shipped else "OUT_OF_STOCK")
                if family == "fault_recovery":
                    tool, kind = (("get_order", "timeout_before"), ("get_order", "unavailable"),
                                  ("apply_change", "internal_error"), ("apply_change", "timeout_after_commit"))[variant % 4]
                    faults = [{"tool": tool, "kind": kind, "times": 1}]
            task = {"schema_version": 1, "task_id": f"TASK-{token}",
                    "group_id": f"GROUP-{association}", "template_id": f"TEMPLATE-{association}",
                    "scenario_family": family, "difficulty": difficulty, "split": split,
                    "provenance": {"kind": "original_synthetic_scripted", "version": "day3-v1"},
                    "visible": {"instruction": instruction, "intent": intent, "slots": slots,
                                "idempotency_key": f"REQUEST-{token}"},
                    "private": {"fixture": fixture, "faults": faults, "user_replies": replies,
                                "goal": goal, "max_calls": 16, "max_events": 40, "max_retries": 1}}
            tasks.append(task)
    validate_splits(tasks)
    return tasks
