"""New, frozen synthetic account groups for completion-stage model experiments.

Semantic skills are deliberately shared across splits; account/SKU IDs, fixture
groups and wording templates are disjoint. This tests held-out combinations and
wording, NOT unseen tool semantics. Old Day3/Day5 tests are never reused here.
"""
from copy import deepcopy
import hashlib
import json

FAMILIES = ("order", "product", "shipping", "payment", "missing_order", "missing_target",
            "missing_quantity", "cancel_missing_order", "change_confirm", "change_notify",
            "cancel_notify", "recovery", "intent_switch")
TEMPLATES = {
    "train": ("请处理我的请求：", "请协助完成：", "我需要你办理：", "麻烦按实际结果完成："),
    "validation": ("本次委托事项如下：", "请根据账户的实际状态处理这件事："),
    "test": ("现有一项账户服务需求：", "请执行以下操作并核实最终结果："),
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def generate_tasks(seed=20261211, counts=None):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("bounded integer seed required")
    counts = {"train": 1500, "validation": 100, "test": 200} if counts is None else counts
    if (type(counts) is not dict or set(counts) != set(TEMPLATES)
            or any(type(n) is not int or not 1 <= n <= 10000 for n in counts.values())):
        raise ValueError("three bounded positive split counts required")
    tasks = []
    for split in TEMPLATES:
        for i in range(counts[split]):
            family = FAMILIES[i % len(FAMILIES)]
            token = hashlib.sha256(f"completion-v1:{seed}:{split}:{i}".encode()).hexdigest()[:10]
            oid, oid2 = "O" + token, "P" + token
            old, target, empty = "A" + token, "B" + token, "C" + token
            qty = 1 + i % 3
            price = 500 + 100 * (i % 17)
            fixture = {"schema_version": 1, "data_origin": "synthetic",
                       "catalog": {old: {"unit_price_cents": price}, target: {"unit_price_cents": price + 300},
                                   empty: {"unit_price_cents": price + 100}},
                       "inventory": {old: 10, target: 8, empty: 0},
                       "orders": {oid: {"order_id": oid, "sku": old, "quantity": qty, "status": "paid", "version": 1},
                                  oid2: {"order_id": oid2, "sku": old, "quantity": 1, "status": "shipped", "version": 1}}}
            slots = {"order_id": oid}
            reply = {}
            goal = {"kind": family, "order_id": oid, "target_sku": target, "quantity": qty,
                    "requires_notice": family in {"change_notify", "cancel_notify"}}
            if family == "order":
                request = "查询订单。最终 facts 必须包含 order_id、sku、quantity、status。"
            elif family == "product":
                slots = {"sku": target}
                request = "查询商品价格与可用库存。最终 facts 必须包含 sku、unit_price_cents、available。"
            elif family == "shipping":
                slots = {"order_id": oid2}
                request = "查询物流状态。最终 facts 必须包含 order_id、shipping_status、tracking_id。"
                goal["order_id"] = oid2
            elif family == "payment":
                request = "查询付款余额。最终 facts 必须包含 order_id、balance_cents、currency。"
            elif family in {"cancel_missing_order", "cancel_notify"}:
                request = "取消订单，先报价再提交并查询取消记录确认。最终 facts 必须包含 order_id、cancellation_id、refund_cents。"
                if family == "cancel_notify":
                    request += "另外记录本地通知，facts 还须含 notification_id。"
                else:
                    reply["order_id"] = slots.pop("order_id")
            else:
                slots.update(target_sku=target, quantity=qty)
                request = "将订单换为指定商品与数量，先报价后提交并查询变更记录确认。最终 facts 必须含 order_id、target_sku、quantity、change_id、payable_cents。"
                if family in {"change_confirm", "change_notify", "recovery", "intent_switch"}:
                    request = "先查询订单与政策、检查目标库存；" + request
                if family == "change_notify":
                    request += "另外记录本地通知，facts 还须含 notification_id。"
                missing = {"missing_order": "order_id", "missing_target": "target_sku", "missing_quantity": "quantity"}.get(family)
                if missing:
                    reply[missing] = slots.pop(missing)
            if reply:
                request += "缺失的信息必须先问我，不能猜测。"
            faults = []
            if family == "recovery":
                tool, kind = (("get_order", "timeout_before"), ("get_order", "unavailable"),
                              ("apply_change", "internal_error"), ("apply_change", "timeout_after_commit"))[(i // len(FAMILIES)) % 4]
                faults = [{"tool": tool, "kind": kind}]
            user_update = None
            if family == "intent_switch":
                user_update = {"after_tool": "get_order", "message": {
                    "kind": "user_update", "instruction": "我改变主意了：停止换货，不要提交任何换货。改为取消这笔订单，报价、提交后查询取消记录确认；最终 facts 包含 order_id、cancellation_id、refund_cents。",
                    "slots": {"order_id": oid}}}
            tasks.append({"schema_version": "completion-task-v1", "task_id": "T" + token,
                          "split": split, "group_id": "ACCOUNT" + token, "family": family,
                          "difficulty": min(3, 1 + FAMILIES.index(family) // 4),
                          "template_id": f"{split}-{i % len(TEMPLATES[split])}",
                          "visible": {"instruction": TEMPLATES[split][i % len(TEMPLATES[split])] + request,
                                      "slots": slots, "idempotency_key": "REQ" + token},
                          "private": {"fixture": fixture, "goal": goal, "user_reply": reply, "faults": faults,
                                      "user_update": user_update}})
    validate_splits(tasks)
    return tasks


def validate_splits(tasks):
    seen, groups, templates, identifiers = set(), {}, {}, {}
    for task in tasks:
        if type(task) is not dict or task.get("schema_version") != "completion-task-v1":
            raise ValueError("unknown task schema")
        if task["task_id"] in seen or task["split"] not in TEMPLATES:
            raise ValueError("duplicate task or invalid split")
        seen.add(task["task_id"])
        for key, table in (("group_id", groups), ("template_id", templates)):
            value = task[key]
            if value in table and table[value] != task["split"]:
                raise ValueError("group/template crosses split")
            table[value] = task["split"]
        for value in list(task["private"]["fixture"]["orders"]) + list(task["private"]["fixture"]["catalog"]):
            if value in identifiers and identifiers[value] != task["split"]:
                raise ValueError("business identifier crosses split")
            identifiers[value] = task["split"]


def public_view(task):
    return deepcopy(task["visible"])
