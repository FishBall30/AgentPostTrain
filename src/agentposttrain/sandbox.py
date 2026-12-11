"""In-memory, deterministic business simulator; not an OS security sandbox."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from threading import RLock
from typing import Any

from .errors import ToolError
from .schema import IDENTIFIER, TOOL_SPECS, tool_schemas, validate_arguments

SERVICE_FEE_CENTS = 200
MAX_ARGUMENT_BYTES = 4096
FAULT_KINDS = {"timeout_before", "unavailable", "internal_error", "timeout_after_commit"}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _valid_identifier(value: Any) -> bool:
    return (type(value) is str and 1 <= len(value) <= 64
            and re.fullmatch(IDENTIFIER["pattern"], value) is not None)


class Sandbox:
    """A session owns its fixture, quotes, changes, idempotency ledger and trace.

    Calls are serialized within this instance. Transactions copy business state
    and swap it only on success. There is no persistence or cross-process lock.
    Faults are controlled by the test harness, never by the six exposed tools.
    """

    _tool_specs = TOOL_SPECS
    _response_loss_tools = frozenset({"apply_change"})

    def __init__(self, fixture: dict[str, Any], max_calls: int = 32) -> None:
        if type(max_calls) is not int or not 1 <= max_calls <= 1000:
            raise ValueError("max_calls must be an integer between 1 and 1000")
        self._state = self._validate_fixture(fixture)
        self._max_calls = max_calls
        self._calls_used = 0
        self._trace: list[dict[str, Any]] = []
        self._faults: dict[str, deque[str]] = {name: deque() for name in self._tool_specs}
        self._lock = RLock()
        self._handlers = {
            "get_order": self._get_order, "get_policy": self._get_policy,
            "check_inventory": self._check_inventory, "quote_change": self._quote_change,
            "apply_change": self._apply_change, "get_change": self._get_change,
        }

    @classmethod
    def from_file(cls, path: str | Path, max_calls: int = 32) -> Sandbox:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), max_calls=max_calls)

    @staticmethod
    def _validate_fixture(fixture: Any) -> dict[str, Any]:
        if (not isinstance(fixture, dict) or type(fixture.get("schema_version")) is not int
                or fixture["schema_version"] != 1):
            raise ValueError("fixture must have schema_version=1")
        if set(fixture) != {"schema_version", "data_origin", "catalog", "inventory", "orders"}:
            raise ValueError("fixture has missing or unexpected fields")
        if fixture.get("data_origin") != "synthetic":
            raise ValueError("this demo accepts only explicitly synthetic fixtures")
        for key in ("catalog", "inventory", "orders"):
            if not isinstance(fixture.get(key), dict) or not fixture[key]:
                raise ValueError(f"fixture.{key} must be a nonempty object")
        catalog, inventory, orders = fixture["catalog"], fixture["inventory"], fixture["orders"]
        if set(catalog) != set(inventory):
            raise ValueError("inventory must contain exactly the catalog SKUs")
        for sku, item in catalog.items():
            if (not _valid_identifier(sku) or not isinstance(item, dict)
                    or set(item) != {"unit_price_cents"}):
                raise ValueError("invalid catalog entry")
            price = item.get("unit_price_cents")
            if type(price) is not int or not 1 <= price <= 1_000_000:
                raise ValueError("unit_price_cents must be an integer in [1, 1000000]")
            if type(inventory[sku]) is not int or not 0 <= inventory[sku] <= 1_000_000:
                raise ValueError("available inventory must be a nonnegative bounded integer")
        for order_id, order in orders.items():
            if (not _valid_identifier(order_id) or not isinstance(order, dict)
                    or set(order) != {"order_id", "sku", "quantity", "status", "version"}
                    or order.get("order_id") != order_id
                    or not _valid_identifier(order.get("sku")) or order["sku"] not in catalog):
                raise ValueError("invalid order reference")
            if type(order.get("quantity")) is not int or not 1 <= order["quantity"] <= 100:
                raise ValueError("order quantity must be an integer in [1, 100]")
            if type(order.get("version")) is not int or not 1 <= order["version"] <= 1_000_000_000:
                raise ValueError("initial order version must be an integer in [1, 1000000000]")
            if type(order.get("status")) is not str or order["status"] not in {"paid", "shipped", "cancelled"}:
                raise ValueError("unsupported order status")
        # Copy only the documented seed fields; callers cannot pre-seed private ledgers.
        return {"schema_version": 1, "data_origin": "synthetic",
                "catalog": deepcopy(catalog), "inventory": deepcopy(inventory),
                "orders": deepcopy(orders), "quotes": {}, "changes": {}, "requests": {},
                "next_quote": 1, "next_change": 1}

    @property
    def calls_used(self) -> int:
        with self._lock:
            return self._calls_used

    @property
    def trace(self) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(self._trace)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._state)

    @staticmethod
    def tool_schemas() -> list[dict[str, Any]]:
        return tool_schemas()

    def inject_fault(self, tool: str, kind: str, times: int = 1) -> None:
        """Queue deterministic simulated faults, without sleeping or network I/O."""
        if (type(tool) is not str or tool not in self._tool_specs
                or type(kind) is not str or kind not in FAULT_KINDS):
            raise ValueError("unknown tool or fault kind")
        if kind == "timeout_after_commit" and tool not in self._response_loss_tools:
            raise ValueError("response-loss injection requires an idempotent write tool")
        if type(times) is not int or not 1 <= times <= self._max_calls:
            raise ValueError("invalid fault count")
        with self._lock:
            if sum(len(queue) for queue in self._faults.values()) + times > self._max_calls:
                raise ValueError("fault queue exceeds session budget")
            self._faults[tool].extend([kind] * times)

    def call(self, tool_name: Any, arguments: Any) -> dict[str, Any]:
        with self._lock:
            safe_tool = tool_name if isinstance(tool_name, str) and len(tool_name) <= 64 else "<invalid-tool>"
            if self._calls_used >= self._max_calls:
                # Rejected overflow attempts do not grow the trace or execute handlers.
                return self._response(safe_tool, None, error=ToolError(
                    "CALL_LIMIT_EXCEEDED", "The session tool-call budget is exhausted."))
            self._calls_used += 1
            call_id = f"CALL-{self._calls_used:04d}"
            before = _digest(self._state)
            safe_arguments: Any = {"invalid_input_type": type(arguments).__name__}
            try:
                try:
                    encoded = _canonical(arguments)
                except (TypeError, ValueError, RecursionError):
                    raise ToolError("INVALID_ARGUMENT", "Arguments must be finite JSON data.") from None
                if len(encoded.encode("utf-8")) > MAX_ARGUMENT_BYTES:
                    safe_arguments = {"truncated": True, "reason": "argument payload exceeds limit"}
                    raise ToolError("INVALID_ARGUMENT", "Argument payload exceeds 4096 bytes.")
                safe_arguments = json.loads(encoded)
                if not isinstance(tool_name, str) or tool_name not in self._handlers:
                    raise ToolError("UNKNOWN_TOOL", "Tool name is not in the allowlist.")
                args = validate_arguments(tool_name, arguments, specs=self._tool_specs)
                fault = self._faults[tool_name].popleft() if self._faults[tool_name] else None
                if fault == "timeout_before":
                    raise ToolError("TOOL_TIMEOUT", "Simulated timeout before execution.", retryable=True)
                if fault == "unavailable":
                    raise ToolError("TOOL_UNAVAILABLE", "Simulated temporary unavailability.", retryable=True)
                # All state changes take place on a private transaction copy.
                working = deepcopy(self._state)
                data = self._handlers[tool_name](working, **args)
                if fault == "internal_error":
                    raise RuntimeError("injected failure before committing working state")
                self._state = working
                if fault == "timeout_after_commit":
                    raise ToolError("EXECUTION_UNKNOWN", "Simulated response loss after execution; use the same idempotency key.",
                                    retryable=True, details={"recovery": "retry_same_idempotency_key"})
                response = self._response(safe_tool, call_id, data=deepcopy(data))
            except ToolError as exc:
                response = self._response(safe_tool, call_id, error=exc)
            except Exception as exc:
                # Rollback occurs because working state has not been assigned.
                # Do not expose a Python traceback as a model-visible tool observation.
                response = self._response(safe_tool, call_id, error=ToolError(
                    "INTERNAL_ERROR", "Internal tool execution failed; inspect the test harness.",
                    details={"exception_type": type(exc).__name__}))
            self._trace.append({"call_id": call_id, "tool": safe_tool,
                                "arguments": safe_arguments, "result": deepcopy(response),
                                "state_before_sha256": before, "state_after_sha256": _digest(self._state)})
            return response

    @staticmethod
    def _response(tool: str, call_id: str | None, data: Any = None,
                  error: ToolError | None = None) -> dict[str, Any]:
        return {"ok": error is None, "tool": tool, "call_id": call_id,
                "data": data if error is None else None,
                "error": error.as_dict() if error else None}

    @staticmethod
    def _find(state: dict[str, Any], collection: str, key: str) -> dict[str, Any]:
        if key not in state[collection]:
            raise ToolError("NOT_FOUND", f"Unknown {collection} identifier.", details={"id": key})
        return state[collection][key]

    @staticmethod
    def _ensure_changeable(order: dict[str, Any]) -> None:
        if order["status"] != "paid":
            raise ToolError("ORDER_NOT_CHANGEABLE", "Only paid, unshipped orders can change.")

    def _get_order(self, state: dict[str, Any], order_id: str) -> dict[str, Any]:
        return self._find(state, "orders", order_id)

    def _get_policy(self, state: dict[str, Any], order_id: str) -> dict[str, Any]:
        order = self._find(state, "orders", order_id)
        return {"order_id": order_id, "eligible": order["status"] == "paid",
                "allowed_status": "paid", "service_fee_cents": SERVICE_FEE_CENTS,
                "currency": "CNY", "max_quantity": 100, "quote_reserves_stock": False}

    def _check_inventory(self, state: dict[str, Any], sku: str, quantity: int) -> dict[str, Any]:
        self._find(state, "catalog", sku)
        available = state["inventory"][sku]
        return {"sku": sku, "requested": quantity, "available": available,
                "sufficient": available >= quantity, "reserved": False}

    def _quote_change(self, state: dict[str, Any], order_id: str,
                      target_sku: str, quantity: int) -> dict[str, Any]:
        order = self._find(state, "orders", order_id)
        self._ensure_changeable(order)
        target = self._find(state, "catalog", target_sku)
        if target_sku == order["sku"] and quantity == order["quantity"]:
            raise ToolError("NO_CHANGE", "The proposed item and quantity equal the current order.")
        delta = target["unit_price_cents"] * quantity - state["catalog"][order["sku"]]["unit_price_cents"] * order["quantity"]
        quote_id = f"QUOTE-{state['next_quote']:04d}"
        quote = {"quote_id": quote_id, "order_id": order_id, "order_version": order["version"],
                 "target_sku": target_sku, "quantity": quantity, "currency": "CNY",
                 "price_delta_cents": delta, "service_fee_cents": SERVICE_FEE_CENTS,
                 "payable_cents": max(delta, 0) + SERVICE_FEE_CENTS,
                 "refund_cents": max(-delta, 0), "consumed": False}
        state["quotes"][quote_id] = quote
        state["next_quote"] += 1
        return quote

    def _apply_change(self, state: dict[str, Any], order_id: str,
                      quote_id: str, idempotency_key: str) -> dict[str, Any]:
        payload = {"order_id": order_id, "quote_id": quote_id}
        previous = state["requests"].get(idempotency_key)
        if previous is not None:
            if previous["payload"] != payload:
                raise ToolError("IDEMPOTENCY_CONFLICT", "Idempotency key was used for another payload.")
            return {**deepcopy(state["changes"][previous["change_id"]]), "idempotent_replay": True}
        order = self._find(state, "orders", order_id)
        quote = self._find(state, "quotes", quote_id)
        if quote["order_id"] != order_id:
            raise ToolError("QUOTE_ORDER_MISMATCH", "Quote belongs to another order.")
        self._ensure_changeable(order)
        if quote["order_version"] != order["version"] or quote["consumed"]:
            raise ToolError("STALE_QUOTE", "Order changed after quote creation; request a new quote.")
        old_sku, old_quantity = order["sku"], order["quantity"]
        target_sku, quantity = quote["target_sku"], quote["quantity"]
        available = state["inventory"][target_sku] + (old_quantity if target_sku == old_sku else 0)
        if available < quantity:
            raise ToolError("OUT_OF_STOCK", "Inventory changed or cannot satisfy the quote.",
                            details={"available_including_release": available, "requested": quantity})
        state["inventory"][old_sku] += old_quantity
        state["inventory"][target_sku] -= quantity
        order.update(sku=target_sku, quantity=quantity, version=order["version"] + 1)
        quote["consumed"] = True
        change_id = f"CHANGE-{state['next_change']:04d}"
        change = {"change_id": change_id, "order_id": order_id, "quote_id": quote_id,
                  "status": "applied", "order_version": order["version"],
                  "old_sku": old_sku, "old_quantity": old_quantity,
                  "target_sku": target_sku, "quantity": quantity,
                  "price_delta_cents": quote["price_delta_cents"],
                  "service_fee_cents": quote["service_fee_cents"],
                  "payable_cents": quote["payable_cents"], "refund_cents": quote["refund_cents"],
                  "currency": "CNY"}
        state["changes"][change_id] = change
        state["requests"][idempotency_key] = {"payload": payload, "change_id": change_id}
        state["next_change"] += 1
        return {**change, "idempotent_replay": False}

    def _get_change(self, state: dict[str, Any], change_id: str) -> dict[str, Any]:
        return self._find(state, "changes", change_id)
