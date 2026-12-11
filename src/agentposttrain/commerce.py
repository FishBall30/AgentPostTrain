"""Fifteen real deterministic commerce tools; the historical six stay unchanged.

Money is integer CNY cents. Notifications are LOCAL records, never real messages.
The inherited copy-and-commit transaction protects every extension including
faults after computation; this remains a single-process educational simulator.
"""
from copy import deepcopy

from .errors import ToolError
from .sandbox import Sandbox
from .schema import IDENTIFIER, TOOL_SPECS, _tool

COMMERCE_SPECS = {
    **TOOL_SPECS,
    "list_orders": _tool("List all orders in this isolated synthetic account."),
    "list_products": _tool("List product IDs and their integer prices in cents."),
    "get_product": _tool("Read product price and available inventory.", sku=IDENTIFIER),
    "get_shipping": _tool("Read shipping status; cancelled orders will not ship.", order_id=IDENTIFIER),
    "get_payment": _tool("Read captured balance and refunds derived from actual commits.", order_id=IDENTIFIER),
    "quote_cancel": _tool("Quote a full cancellation, bound to current order version.", order_id=IDENTIFIER),
    "apply_cancel": _tool("Cancel paid unshipped order atomically; retry with same key.",
                          order_id=IDENTIFIER, cancellation_quote_id=IDENTIFIER, idempotency_key=IDENTIFIER),
    "get_cancellation": _tool("Read an actual committed cancellation.", cancellation_id=IDENTIFIER),
    "send_notification": _tool("Record a LOCAL notice for a committed change or cancellation; sends no network message.",
                               order_id=IDENTIFIER, operation_id=IDENTIFIER, idempotency_key=IDENTIFIER),
}


class CommerceSandbox(Sandbox):
    _tool_specs = COMMERCE_SPECS
    _response_loss_tools = frozenset({"apply_change", "apply_cancel", "send_notification"})

    def __init__(self, fixture, max_calls=48):
        super().__init__(fixture, max_calls=max_calls)
        self._state.update(cancellation_quotes={}, cancellations={}, notifications={},
                           cancel_requests={}, notification_requests={}, next_cancellation_quote=1,
                           next_cancellation=1, next_notification=1)
        self._state["initial_payments"] = {
            oid: self._state["catalog"][order["sku"]]["unit_price_cents"] * order["quantity"]
            for oid, order in self._state["orders"].items()}
        self._state["initial_refunds"] = {
            oid: self._state["initial_payments"][oid] if order["status"] == "cancelled" else 0
            for oid, order in self._state["orders"].items()}
        for name in COMMERCE_SPECS:
            self._handlers[name] = getattr(self, "_" + name)

    @staticmethod
    def tool_schemas():
        return [{"type": "function", "function": {"name": name, **deepcopy(spec)}}
                for name, spec in COMMERCE_SPECS.items()]

    def _list_orders(self, state):
        return {"orders": [deepcopy(state["orders"][key]) for key in sorted(state["orders"])]}

    def _list_products(self, state):
        return {"products": [{"sku": key, **deepcopy(state["catalog"][key])}
                             for key in sorted(state["catalog"])]}

    def _get_product(self, state, sku):
        return {"sku": sku, **self._find(state, "catalog", sku),
                "available": state["inventory"][sku], "currency": "CNY"}

    def _get_shipping(self, state, order_id):
        order = self._find(state, "orders", order_id)
        status = {"paid": "not_shipped", "shipped": "in_transit", "cancelled": "cancelled"}[order["status"]]
        return {"order_id": order_id, "shipping_status": status,
                "tracking_id": "TRACK-" + order_id if order["status"] == "shipped" else None}

    def _get_payment(self, state, order_id):
        self._find(state, "orders", order_id)
        captures = state["initial_payments"][order_id]
        refunds = state["initial_refunds"][order_id]
        for change in state["changes"].values():
            if change["order_id"] == order_id:
                captures += change["payable_cents"]
                refunds += change["refund_cents"]
        for cancellation in state["cancellations"].values():
            if cancellation["order_id"] == order_id:
                refunds += cancellation["refund_cents"]
        return {"order_id": order_id, "captured_cents": captures, "refunded_cents": refunds,
                "balance_cents": captures - refunds, "currency": "CNY"}

    def _quote_cancel(self, state, order_id):
        order = self._find(state, "orders", order_id)
        self._ensure_changeable(order)
        quote_id = f"CQUOTE-{state['next_cancellation_quote']:04d}"
        quote = {"cancellation_quote_id": quote_id, "order_id": order_id,
                 "order_version": order["version"], "consumed": False,
                 "refund_cents": self._get_payment(state, order_id)["balance_cents"], "currency": "CNY"}
        state["cancellation_quotes"][quote_id] = quote
        state["next_cancellation_quote"] += 1
        return quote

    def _apply_cancel(self, state, order_id, cancellation_quote_id, idempotency_key):
        payload = {"order_id": order_id, "cancellation_quote_id": cancellation_quote_id}
        previous = state["cancel_requests"].get(idempotency_key)
        if previous is not None:
            if previous["payload"] != payload:
                raise ToolError("IDEMPOTENCY_CONFLICT", "Cancellation key belongs to another payload.")
            return {**state["cancellations"][previous["cancellation_id"]], "idempotent_replay": True}
        order = self._find(state, "orders", order_id)
        quote = self._find(state, "cancellation_quotes", cancellation_quote_id)
        if quote["order_id"] != order_id:
            raise ToolError("QUOTE_ORDER_MISMATCH", "Cancellation quote belongs to another order.")
        self._ensure_changeable(order)
        if quote["consumed"] or quote["order_version"] != order["version"]:
            raise ToolError("STALE_QUOTE", "Cancellation quote no longer matches the order.")
        state["inventory"][order["sku"]] += order["quantity"]
        order.update(status="cancelled", version=order["version"] + 1)
        quote["consumed"] = True
        cid = f"CANCEL-{state['next_cancellation']:04d}"
        result = {"cancellation_id": cid, "order_id": order_id,
                  "cancellation_quote_id": cancellation_quote_id, "status": "cancelled",
                  "order_version": order["version"], "refund_cents": quote["refund_cents"], "currency": "CNY"}
        state["cancellations"][cid] = result
        state["cancel_requests"][idempotency_key] = {"payload": payload, "cancellation_id": cid}
        state["next_cancellation"] += 1
        return {**result, "idempotent_replay": False}

    def _get_cancellation(self, state, cancellation_id):
        return self._find(state, "cancellations", cancellation_id)

    def _send_notification(self, state, order_id, operation_id, idempotency_key):
        self._find(state, "orders", order_id)
        payload = {"order_id": order_id, "operation_id": operation_id}
        previous = state["notification_requests"].get(idempotency_key)
        if previous is not None:
            if previous["payload"] != payload:
                raise ToolError("IDEMPOTENCY_CONFLICT", "Notification key belongs to another payload.")
            return {**state["notifications"][previous["notification_id"]], "idempotent_replay": True}
        operation = state["changes"].get(operation_id, state["cancellations"].get(operation_id))
        if operation is None or operation["order_id"] != order_id:
            raise ToolError("NOT_FOUND", "Notification must reference a committed operation on this order.")
        nid = f"NOTICE-{state['next_notification']:04d}"
        result = {"notification_id": nid, "order_id": order_id, "operation_id": operation_id,
                  "status": "recorded_locally", "external_delivery": False}
        state["notifications"][nid] = result
        state["notification_requests"][idempotency_key] = {"payload": payload, "notification_id": nid}
        state["next_notification"] += 1
        return {**result, "idempotent_replay": False}
