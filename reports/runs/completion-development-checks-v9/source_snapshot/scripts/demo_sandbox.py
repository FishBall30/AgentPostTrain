"""Run scripted, synthetic shop scenarios; this is not an LLM evaluation."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentposttrain import Sandbox  # noqa: E402


def error_code(result: dict[str, Any]) -> Any:
    error = result.get("error")
    return error.get("code") if isinstance(error, dict) else None


def data_value(result: dict[str, Any], key: str) -> Any:
    data = result.get("data")
    return data.get(key) if isinstance(data, dict) else None


def check(actual: Any, expected: Any) -> dict[str, Any]:
    return {"expected": expected, "actual": actual, "passed": actual == expected}


def business_state(state: dict[str, Any]) -> dict[str, Any]:
    """Exclude trace, quote, request and identifier bookkeeping."""
    return {key: deepcopy(state.get(key)) for key in ("orders", "inventory", "changes")}


def changed_order_checks(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    order = state.get("orders", {}).get("ORD-001", {})
    inventory = state.get("inventory", {})
    return {
        "order_sku": check(order.get("sku"), "SKU-B"),
        "order_quantity": check(order.get("quantity"), 2),
        "order_version": check(order.get("version"), 2),
        "inventory_a": check(inventory.get("SKU-A"), 12),
        "inventory_b": check(inventory.get("SKU-B"), 1),
        "inventory_c": check(inventory.get("SKU-C"), 0),
        "one_change": check(len(state.get("changes", {})), 1),
    }


def scenario_report(
    name: str,
    inputs: dict[str, Any],
    sandbox: Sandbox,
    checks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "name": name,
        "input": inputs,
        "trace": deepcopy(sandbox.trace),
        "final_state": sandbox.snapshot(),
        "expected_checks": checks,
        "passed": all(item["passed"] for item in checks.values()),
    }


def normal_change(fixture: Path) -> dict[str, Any]:
    sandbox = Sandbox.from_file(fixture, max_calls=32)
    calls = [
        sandbox.call("get_order", {"order_id": "ORD-001"}),
        sandbox.call("get_policy", {"order_id": "ORD-001"}),
        sandbox.call("check_inventory", {"sku": "SKU-B", "quantity": 2}),
        sandbox.call(
            "quote_change",
            {"order_id": "ORD-001", "target_sku": "SKU-B", "quantity": 2},
        ),
    ]
    applied = sandbox.call(
        "apply_change",
        {
            "order_id": "ORD-001",
            "quote_id": data_value(calls[-1], "quote_id"),
            "idempotency_key": "demo-normal-001",
        },
    )
    calls.append(applied)
    calls.append(sandbox.call("get_change", {"change_id": data_value(applied, "change_id")}))
    checks = changed_order_checks(sandbox.snapshot())
    checks["six_tool_calls_succeeded"] = check([item.get("ok") for item in calls], [True] * 6)
    checks["change_status"] = check(data_value(calls[-1], "status"), "applied")
    return scenario_report(
        "normal_six_tool_change",
        {"order_id": "ORD-001", "target_sku": "SKU-B", "quantity": 2},
        sandbox,
        checks,
    )


def scripted_clarification(fixture: Path) -> dict[str, Any]:
    sandbox = Sandbox.from_file(fixture, max_calls=32)
    before = business_state(sandbox.snapshot())
    missing = sandbox.call("get_order", {})
    # The script supplies the missing argument. No model generates a question.
    supplied = sandbox.call("get_order", {"order_id": "ORD-001"})
    return scenario_report(
        "scripted_clarification",
        {
            "initial_arguments": {},
            "script_supplied_arguments": {"order_id": "ORD-001"},
            "clarification_source": "scripted; no LLM or learned clarification",
        },
        sandbox,
        {
            "missing_argument_rejected": check(missing.get("ok"), False),
            "missing_argument_error": check(error_code(missing), "INVALID_ARGUMENT"),
            "supplied_argument_accepted": check(supplied.get("ok"), True),
            "no_business_mutation": check(business_state(sandbox.snapshot()), before),
        },
    )


def timeout_recovery(fixture: Path) -> dict[str, Any]:
    sandbox = Sandbox.from_file(fixture, max_calls=32)
    quote = sandbox.call(
        "quote_change",
        {"order_id": "ORD-001", "target_sku": "SKU-B", "quantity": 2},
    )
    arguments = {
        "order_id": "ORD-001",
        "quote_id": data_value(quote, "quote_id"),
        "idempotency_key": "demo-timeout-001",
    }
    sandbox.inject_fault("apply_change", "timeout_after_commit")
    first = sandbox.call("apply_change", arguments)
    after_unknown = sandbox.snapshot()
    # The request outcome is unknown, so retry the same request with the same key.
    replay = sandbox.call("apply_change", arguments)
    after_replay = sandbox.snapshot()
    change_id = data_value(replay, "change_id")
    retrieved = sandbox.call("get_change", {"change_id": change_id})
    committed_ids = list(after_unknown.get("changes", {}))
    checks = changed_order_checks(sandbox.snapshot())
    checks.update(
        {
            "quote_succeeded": check(quote.get("ok"), True),
            "first_call_not_reported_success": check(first.get("ok"), False),
            "first_call_unknown": check(error_code(first), "EXECUTION_UNKNOWN"),
            "commit_exists_after_unknown": check(len(committed_ids), 1),
            "retry_succeeded": check(replay.get("ok"), True),
            "retry_is_idempotent_replay": check(data_value(replay, "idempotent_replay"), True),
            "retry_returns_original_change": check(
                change_id, committed_ids[0] if len(committed_ids) == 1 else "missing-single-change"
            ),
            "retry_did_not_mutate_business_state": check(
                business_state(after_replay), business_state(after_unknown)
            ),
            "change_can_be_queried": check(retrieved.get("ok"), True),
            "change_status": check(data_value(retrieved, "status"), "applied"),
        }
    )
    return scenario_report(
        "timeout_after_commit_idempotent_retry",
        {
            "order_id": "ORD-001",
            "target_sku": "SKU-B",
            "quantity": 2,
            "fault": "timeout_after_commit",
            "retry_reuses_arguments_and_idempotency_key": True,
        },
        sandbox,
        checks,
    )


def out_of_stock(fixture: Path) -> dict[str, Any]:
    sandbox = Sandbox.from_file(fixture, max_calls=32)
    before = business_state(sandbox.snapshot())
    quote = sandbox.call(
        "quote_change",
        {"order_id": "ORD-001", "target_sku": "SKU-C", "quantity": 1},
    )
    # Quotes do not reserve stock; application checks the current inventory.
    rejected = sandbox.call(
        "apply_change",
        {
            "order_id": "ORD-001",
            "quote_id": data_value(quote, "quote_id"),
            "idempotency_key": "demo-out-of-stock-001",
        },
    )
    return scenario_report(
        "out_of_stock_rejection",
        {"order_id": "ORD-001", "target_sku": "SKU-C", "quantity": 1},
        sandbox,
        {
            "quote_created_without_reservation": check(quote.get("ok"), True),
            "application_rejected": check(rejected.get("ok"), False),
            "out_of_stock_error": check(error_code(rejected), "OUT_OF_STOCK"),
            "no_business_mutation": check(business_state(sandbox.snapshot()), before),
        },
    )


def main() -> int:
    # Keep redirected JSON and diagnostics readable across Windows locales.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", type=Path, default=PROJECT_ROOT / "data" / "samples" / "shop_state.json"
    )
    parser.add_argument("--output", type=Path, help="Write JSON to a new file; refuse existing paths.")
    args = parser.parse_args()
    try:
        scenarios = [
            normal_change(args.fixture),
            scripted_clarification(args.fixture),
            timeout_recovery(args.fixture),
            out_of_stock(args.fixture),
        ]
        report = {
            "kind": "scripted_synthetic_sandbox_demo",
            "is_model_evaluation": False,
            "data_origin": "synthetic",
            "scenarios": scenarios,
            "passed": all(item["passed"] for item in scenarios),
        }
        encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output is None:
            sys.stdout.write(encoded)
        else:
            # Exclusive creation protects previous evidence from accidental overwrite.
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(encoded)
        return 0 if report["passed"] else 1
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"demo_sandbox: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
