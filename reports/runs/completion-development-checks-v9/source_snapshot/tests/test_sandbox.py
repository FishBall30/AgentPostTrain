"""Contract tests for the local synthetic shop sandbox (standard library only)."""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import threading
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentposttrain import Sandbox  # noqa: E402


FIXTURE = ROOT / "data" / "samples" / "shop_state.json"


class SandboxContractTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = Sandbox.from_file(FIXTURE, max_calls=32)

    def successful_call(self, tool, arguments, sandbox=None):
        sandbox = sandbox if sandbox is not None else self.sandbox
        result = sandbox.call(tool, arguments)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["tool"], tool)
        self.assertIn("call_id", result)
        self.assertIsNone(result["error"])
        self.assertIsInstance(result["data"], dict)
        return result["data"]

    def failed_call(self, tool, arguments, code, *, sandbox=None,
                    retryable=None, unchanged=True):
        sandbox = sandbox if sandbox is not None else self.sandbox
        before = sandbox.snapshot()
        result = sandbox.call(tool, arguments)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["tool"], tool)
        self.assertIn("call_id", result)
        self.assertEqual(result["error"]["code"], code, result)
        if retryable is not None:
            self.assertIs(result["error"]["retryable"], retryable)
        if unchanged:
            self.assertEqual(sandbox.snapshot(), before)
        return result

    def quote(self, order_id="ORD-001", target_sku="SKU-B", quantity=2):
        return self.successful_call("quote_change", {
            "order_id": order_id,
            "target_sku": target_sku,
            "quantity": quantity,
        })

    def apply(self, quote_id, order_id="ORD-001", key="request-001"):
        return self.successful_call("apply_change", {
            "order_id": order_id,
            "quote_id": quote_id,
            "idempotency_key": key,
        })

    def test_fixture_has_declared_synthetic_origin(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(fixture["schema_version"], 1)
        self.assertEqual(fixture["data_origin"], "synthetic")
        self.assertEqual(self.sandbox.calls_used, 0)
        self.assertEqual(self.sandbox.trace, [])

    def test_six_tools_have_strict_function_schemas(self):
        expected_parameters = {
            "get_order": {"order_id"},
            "get_policy": {"order_id"},
            "check_inventory": {"sku", "quantity"},
            "quote_change": {"order_id", "target_sku", "quantity"},
            "apply_change": {"order_id", "quote_id", "idempotency_key"},
            "get_change": {"change_id"},
        }
        schemas = self.sandbox.tool_schemas()
        self.assertEqual(len(schemas), len(expected_parameters))
        by_name = {entry["function"]["name"]: entry for entry in schemas}
        self.assertEqual(set(by_name), set(expected_parameters))
        for name, parameter_names in expected_parameters.items():
            with self.subTest(tool=name):
                entry = by_name[name]
                self.assertEqual(entry["type"], "function")
                parameters = entry["function"]["parameters"]
                self.assertEqual(parameters["type"], "object")
                self.assertEqual(set(parameters["properties"]), parameter_names)
                self.assertEqual(set(parameters["required"]), parameter_names)
                self.assertIs(parameters["additionalProperties"], False)

    def test_get_order_returns_initial_order_without_mutation(self):
        before = self.sandbox.snapshot()
        order = self.successful_call("get_order", {"order_id": "ORD-001"})
        self.assertEqual(order["sku"], "SKU-A")
        self.assertEqual(order["quantity"], 2)
        self.assertEqual(order["status"], "paid")
        self.assertEqual(order["version"], 1)
        self.assertEqual(self.sandbox.snapshot(), before)

    def test_policy_and_inventory_queries_do_not_mutate_business_state(self):
        before = self.sandbox.snapshot()
        self.successful_call("get_policy", {"order_id": "ORD-001"})
        self.successful_call("check_inventory", {"sku": "SKU-B", "quantity": 2})
        self.assertEqual(self.sandbox.snapshot(), before)

    def test_quote_has_hand_calculated_prices_and_does_not_reserve_inventory(self):
        before = self.sandbox.snapshot()
        quote = self.quote()
        self.assertTrue(quote["quote_id"])
        self.assertEqual(quote["price_delta_cents"], 1000)
        self.assertEqual(quote["service_fee_cents"], 200)
        self.assertEqual(quote["payable_cents"], 1200)
        self.assertEqual(quote["refund_cents"], 0)
        after = self.sandbox.snapshot()
        for field in ("orders", "inventory", "catalog", "changes", "requests"):
            self.assertEqual(after[field], before[field], field)
        self.assertIn(quote["quote_id"], after["quotes"])

    def test_apply_updates_order_and_stock_and_can_be_queried(self):
        quote = self.quote()
        change = self.apply(quote["quote_id"])
        self.assertIs(change["idempotent_replay"], False)
        state = self.sandbox.snapshot()
        self.assertEqual(state["inventory"]["SKU-A"], 12)
        self.assertEqual(state["inventory"]["SKU-B"], 1)
        self.assertEqual(state["inventory"]["SKU-C"], 0)
        self.assertEqual(state["orders"]["ORD-001"]["sku"], "SKU-B")
        self.assertEqual(state["orders"]["ORD-001"]["quantity"], 2)
        self.assertEqual(state["orders"]["ORD-001"]["version"], 2)
        self.assertEqual(len(state["changes"]), 1)
        self.assertEqual(len(state["requests"]), 1)
        recorded = self.successful_call("get_change", {"change_id": change["change_id"]})
        self.assertEqual(recorded["status"], "applied")

    def test_same_key_and_payload_replays_without_reapplying(self):
        quote = self.quote()
        first = self.apply(quote["quote_id"])
        committed = self.sandbox.snapshot()
        second = self.apply(quote["quote_id"])
        self.assertEqual(second["change_id"], first["change_id"])
        self.assertIs(second["idempotent_replay"], True)
        self.assertEqual(self.sandbox.snapshot(), committed)

    def test_same_key_with_different_order_or_quote_is_conflict(self):
        first_quote = self.quote()
        second_quote = self.quote(order_id="ORD-003", quantity=1)
        self.apply(first_quote["quote_id"])
        self.failed_call("apply_change", {
            "order_id": "ORD-003",
            "quote_id": second_quote["quote_id"],
            "idempotency_key": "request-001",
        }, "IDEMPOTENCY_CONFLICT")

    def test_an_old_quote_cannot_change_an_updated_order(self):
        old_quote = self.quote()
        selected_quote = self.quote(quantity=1)
        self.apply(selected_quote["quote_id"])
        self.failed_call("apply_change", {
            "order_id": "ORD-001",
            "quote_id": old_quote["quote_id"],
            "idempotency_key": "request-stale",
        }, "STALE_QUOTE")

    def test_shipped_order_cannot_be_quoted(self):
        self.failed_call("quote_change", {
            "order_id": "ORD-002", "target_sku": "SKU-B", "quantity": 1,
        }, "ORDER_NOT_CHANGEABLE")

    def test_quote_is_allowed_without_stock_but_apply_rejects_atomically(self):
        # Pricing is separate from availability; only apply is the stock gate.
        inventory = self.successful_call("check_inventory", {"sku": "SKU-C", "quantity": 1})
        self.assertIs(inventory["sufficient"], False)
        quote = self.quote(target_sku="SKU-C", quantity=1)
        self.failed_call("apply_change", {
            "order_id": "ORD-001", "quote_id": quote["quote_id"], "idempotency_key": "no-stock-key",
        }, "OUT_OF_STOCK")

    def test_quote_rejects_no_change(self):
        self.failed_call("quote_change", {
            "order_id": "ORD-001", "target_sku": "SKU-A", "quantity": 2,
        }, "NO_CHANGE")

    def test_unknown_business_entities_are_not_found_without_mutation(self):
        cases = [
            ("get_order", {"order_id": "ORD-MISSING"}),
            ("get_policy", {"order_id": "ORD-MISSING"}),
            ("check_inventory", {"sku": "SKU-MISSING", "quantity": 1}),
            ("quote_change", {"order_id": "ORD-MISSING", "target_sku": "SKU-B", "quantity": 1}),
            ("quote_change", {"order_id": "ORD-001", "target_sku": "SKU-MISSING", "quantity": 1}),
            ("apply_change", {"order_id": "ORD-001", "quote_id": "QUOTE-MISSING", "idempotency_key": "missing-key"}),
            ("get_change", {"change_id": "CHANGE-MISSING"}),
        ]
        for tool, arguments in cases:
            with self.subTest(tool=tool, arguments=arguments):
                self.failed_call(tool, arguments, "NOT_FOUND")

    def test_unknown_tool_is_rejected_without_business_mutation(self):
        self.failed_call("delete_all_orders", {}, "UNKNOWN_TOOL")

    def test_missing_fields_are_reported_for_clarification(self):
        result = self.failed_call("quote_change", {"order_id": "ORD-001"}, "INVALID_ARGUMENT")
        missing = result["error"]["details"]["missing"]
        self.assertIsInstance(missing, list)
        self.assertEqual(set(missing), {"target_sku", "quantity"})

    def test_extra_argument_is_not_silently_ignored(self):
        self.failed_call("get_order", {"order_id": "ORD-001", "admin": True}, "INVALID_ARGUMENT")

    def test_arguments_must_be_a_dictionary(self):
        for arguments in (None, [], "ORD-001", 1, True):
            with self.subTest(arguments=arguments):
                self.failed_call("get_order", arguments, "INVALID_ARGUMENT")

    def test_identifiers_reject_wrong_types_blanks_and_illegal_characters(self):
        for order_id in (None, 1, True, [], {}, "", " ", "ORD 001", "../ORD-001"):
            with self.subTest(order_id=order_id):
                self.failed_call("get_order", {"order_id": order_id}, "INVALID_ARGUMENT")

    def test_quantities_reject_bool_non_integer_and_out_of_range(self):
        for quantity in (True, False, 1.0, "1", None, -1, 0, 101):
            with self.subTest(quantity=quantity):
                self.failed_call("check_inventory", {"sku": "SKU-B", "quantity": quantity}, "INVALID_ARGUMENT")

    def test_each_tool_rejects_missing_arguments(self):
        for tool in ("get_order", "get_policy", "check_inventory", "quote_change", "apply_change", "get_change"):
            with self.subTest(tool=tool):
                result = self.failed_call(tool, {}, "INVALID_ARGUMENT")
                self.assertTrue(result["error"]["details"]["missing"])

    def test_mutating_query_result_snapshot_or_trace_cannot_mutate_internal_state(self):
        order = self.successful_call("get_order", {"order_id": "ORD-001"})
        expected_state = self.sandbox.snapshot()
        expected_trace = copy.deepcopy(self.sandbox.trace)
        order["sku"] = "MUTATED"
        snapshot = self.sandbox.snapshot()
        snapshot["orders"]["ORD-001"]["quantity"] = 999
        snapshot["inventory"].clear()
        trace = self.sandbox.trace

        def mutate_nested(value):
            if isinstance(value, dict):
                for child in list(value.values()):
                    mutate_nested(child)
                value["injected"] = True
            elif isinstance(value, list):
                for child in list(value):
                    mutate_nested(child)
                value.clear()

        mutate_nested(trace)
        self.assertEqual(self.sandbox.snapshot(), expected_state)
        self.assertEqual(self.sandbox.trace, expected_trace)

    def test_mutating_source_fixture_cannot_mutate_internal_state(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        sandbox = Sandbox(fixture)
        expected = sandbox.snapshot()
        fixture["orders"]["ORD-001"]["quantity"] = 999
        fixture["inventory"]["SKU-B"] = 999
        fixture.clear()
        self.assertEqual(sandbox.snapshot(), expected)

    def test_invalid_calls_also_consume_budget_and_limit_prevents_execution(self):
        sandbox = Sandbox.from_file(FIXTURE, max_calls=2)
        self.failed_call("get_order", {}, "INVALID_ARGUMENT", sandbox=sandbox)
        self.failed_call("unknown", {}, "UNKNOWN_TOOL", sandbox=sandbox)
        self.assertEqual(sandbox.calls_used, 2)
        trace = sandbox.trace
        self.assertEqual(len(trace), 2)
        for _ in range(3):
            self.failed_call("quote_change", {
                "order_id": "ORD-001", "target_sku": "SKU-B", "quantity": 2,
            }, "CALL_LIMIT_EXCEEDED", sandbox=sandbox)
        self.assertEqual(sandbox.calls_used, 2)
        self.assertEqual(sandbox.trace, trace)

    def test_before_execution_faults_have_no_side_effects_and_are_consumed(self):
        for kind, code, retryable in (
            ("timeout_before", "TOOL_TIMEOUT", True),
            ("unavailable", "TOOL_UNAVAILABLE", True),
            ("internal_error", "INTERNAL_ERROR", False),
        ):
            with self.subTest(kind=kind):
                sandbox = Sandbox.from_file(FIXTURE)
                quote = self.successful_call("quote_change", {
                    "order_id": "ORD-001", "target_sku": "SKU-B", "quantity": 2,
                }, sandbox=sandbox)
                arguments = {"order_id": "ORD-001", "quote_id": quote["quote_id"], "idempotency_key": "fault-key"}
                sandbox.inject_fault("apply_change", kind, times=1)
                self.failed_call("apply_change", arguments, code, sandbox=sandbox, retryable=retryable)
                recovered = self.successful_call("apply_change", arguments, sandbox=sandbox)
                self.assertIs(recovered["idempotent_replay"], False)
                self.assertEqual(sandbox.snapshot()["inventory"]["SKU-B"], 1)

    def test_configured_fault_count_is_respected(self):
        self.sandbox.inject_fault("get_order", "unavailable", times=2)
        for _ in range(2):
            self.failed_call("get_order", {"order_id": "ORD-001"}, "TOOL_UNAVAILABLE", retryable=True)
        self.successful_call("get_order", {"order_id": "ORD-001"})

    def test_timeout_after_commit_is_recovered_by_same_idempotency_key(self):
        quote = self.quote()
        arguments = {"order_id": "ORD-001", "quote_id": quote["quote_id"], "idempotency_key": "uncertain-key"}
        self.sandbox.inject_fault("apply_change", "timeout_after_commit", times=1)
        self.failed_call("apply_change", arguments, "EXECUTION_UNKNOWN", retryable=True, unchanged=False)
        committed = self.sandbox.snapshot()
        self.assertEqual(committed["orders"]["ORD-001"]["version"], 2)
        self.assertEqual(committed["inventory"]["SKU-A"], 12)
        self.assertEqual(committed["inventory"]["SKU-B"], 1)
        self.assertEqual(len(committed["changes"]), 1)
        recovered = self.successful_call("apply_change", arguments)
        self.assertIs(recovered["idempotent_replay"], True)
        self.assertIn(recovered["change_id"], committed["changes"])
        self.assertEqual(self.sandbox.snapshot(), committed)

    def test_concurrent_changes_cannot_oversell_last_stock(self):
        quotes = {
            order_id: self.quote(order_id=order_id, quantity=3)
            for order_id in ("ORD-001", "ORD-003")
        }
        barrier = threading.Barrier(2)

        def compete(order_id):
            barrier.wait(timeout=5)
            return order_id, self.sandbox.call("apply_change", {
                "order_id": order_id,
                "quote_id": quotes[order_id]["quote_id"],
                "idempotency_key": "race-" + order_id,
            })

        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(compete, quotes))
        winners = [(order_id, result) for order_id, result in outcomes if result["ok"]]
        losers = [(order_id, result) for order_id, result in outcomes if not result["ok"]]
        self.assertEqual(len(winners), 1, outcomes)
        self.assertEqual(len(losers), 1, outcomes)
        self.assertEqual(losers[0][1]["error"]["code"], "OUT_OF_STOCK")
        state = self.sandbox.snapshot()
        winner_id, _ = winners[0]
        loser_id, _ = losers[0]
        self.assertEqual(state["inventory"]["SKU-B"], 0)
        self.assertEqual(state["inventory"]["SKU-A"], 12 if winner_id == "ORD-001" else 11)
        self.assertEqual(state["orders"][winner_id]["quantity"], 3)
        self.assertEqual(state["orders"][winner_id]["version"], 2)
        self.assertEqual(state["orders"][loser_id]["sku"], "SKU-A")
        self.assertEqual(state["orders"][loser_id]["version"], 1)
        self.assertEqual(len(state["changes"]), 1)
        self.assertEqual(len(state["requests"]), 1)

    def test_fixture_version_requires_integer_one(self):
        for version in (True, 1.0, "1", None, 0, 2):
            with self.subTest(version=version):
                fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
                fixture["schema_version"] = version
                with self.assertRaises(ValueError):
                    Sandbox(fixture)

    def test_fixture_rejects_bool_or_invalid_business_integers(self):
        mutations = (
            lambda fixture: fixture["inventory"].update({"SKU-B": True}),
            lambda fixture: fixture["inventory"].update({"SKU-B": -1}),
            lambda fixture: fixture["catalog"]["SKU-A"].update(unit_price_cents=True),
            lambda fixture: fixture["orders"]["ORD-001"].update(quantity=True),
            lambda fixture: fixture["orders"]["ORD-001"].update(version=True),
            lambda fixture: fixture["orders"]["ORD-001"].update(version=10**5000),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
                mutate(fixture)
                with self.assertRaises(ValueError):
                    Sandbox(fixture)

    def test_fixture_rejects_unrecognized_fields_at_every_supported_level(self):
        mutations = (
            lambda fixture: fixture.update(requests={"preseeded": "untrusted"}),
            lambda fixture: fixture["catalog"]["SKU-A"].update(note=float("nan")),
            lambda fixture: fixture["orders"]["ORD-001"].update(extra_metadata="untrusted"),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
                mutate(fixture)
                with self.assertRaises(ValueError):
                    Sandbox(fixture)

    def test_fixture_rejects_invalid_reference_and_status_types_as_value_errors(self):
        mutations = (
            lambda fixture: fixture["orders"]["ORD-001"].update(sku=[]),
            lambda fixture: fixture["orders"]["ORD-001"].update(status=[]),
            lambda fixture: fixture["orders"]["ORD-001"].update(sku="SKU-MISSING"),
            lambda fixture: fixture["orders"]["ORD-001"].update(order_id="ORD-OTHER"),
            lambda fixture: fixture.update(data_origin="real_customer_data"),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
                mutate(fixture)
                with self.assertRaises(ValueError):
                    Sandbox(fixture)

    def test_fixture_rejects_missing_required_seed_sections(self):
        for key in ("schema_version", "data_origin", "catalog", "inventory", "orders"):
            with self.subTest(missing=key):
                fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
                del fixture[key]
                with self.assertRaises(ValueError):
                    Sandbox(fixture)

    def test_mutating_returned_schema_does_not_weaken_validation(self):
        schemas = self.sandbox.tool_schemas()
        for entry in schemas:
            if entry["function"]["name"] == "check_inventory":
                parameters = entry["function"]["parameters"]
                parameters["properties"]["quantity"]["type"] = "string"
                parameters["required"].clear()
                parameters["additionalProperties"] = True
        self.failed_call("check_inventory", {"sku": "SKU-B", "quantity": "1"}, "INVALID_ARGUMENT")
        self.failed_call("check_inventory", {}, "INVALID_ARGUMENT")

    def test_mutating_returned_quote_cannot_change_server_side_price_or_quantity(self):
        quote = self.quote()
        quote_id = quote["quote_id"]
        quote.update(quantity=100, target_sku="SKU-C", payable_cents=0, consumed=True)
        change = self.apply(quote_id)
        self.assertEqual(change["payable_cents"], 1200)
        self.assertEqual(change["quantity"], 2)
        self.assertEqual(change["target_sku"], "SKU-B")
        self.assertEqual(self.sandbox.snapshot()["inventory"]["SKU-B"], 1)

    def test_quote_cannot_be_applied_to_a_different_order(self):
        quote = self.quote()
        self.failed_call("apply_change", {
            "order_id": "ORD-003", "quote_id": quote["quote_id"], "idempotency_key": "foreign-quote-key",
        }, "QUOTE_ORDER_MISMATCH")

    def test_same_key_with_same_order_but_different_quote_is_conflict(self):
        first_quote = self.quote()
        second_quote = self.quote(quantity=1)
        self.apply(first_quote["quote_id"])
        self.failed_call("apply_change", {
            "order_id": "ORD-001", "quote_id": second_quote["quote_id"], "idempotency_key": "request-001",
        }, "IDEMPOTENCY_CONFLICT")

    def test_same_sku_change_can_reuse_previously_allocated_units(self):
        # 10 unreserved SKU-A units plus the order's 2 units permit quantity 12.
        quote = self.quote(target_sku="SKU-A", quantity=12)
        self.apply(quote["quote_id"])
        state = self.sandbox.snapshot()
        self.assertEqual(state["inventory"]["SKU-A"], 0)
        self.assertEqual(state["inventory"]["SKU-B"], 3)
        self.assertEqual(state["orders"]["ORD-001"]["quantity"], 12)
        self.assertEqual(state["orders"]["ORD-001"]["version"], 2)

    def test_same_sku_change_cannot_exceed_available_and_allocated_units(self):
        quote = self.quote(target_sku="SKU-A", quantity=13)
        self.failed_call("apply_change", {
            "order_id": "ORD-001", "quote_id": quote["quote_id"], "idempotency_key": "same-sku-excess",
        }, "OUT_OF_STOCK")

    def test_non_json_and_non_finite_arguments_return_structured_errors(self):
        cyclic = {}
        cyclic["order_id"] = cyclic
        for arguments in ({"order_id": float("nan")}, {"order_id": float("inf")},
                          {"order_id": {1, 2}}, cyclic):
            with self.subTest(argument_type=type(arguments["order_id"]).__name__):
                self.failed_call("get_order", arguments, "INVALID_ARGUMENT")

    def test_concurrent_same_key_requests_commit_only_once(self):
        quote = self.quote()
        barrier = threading.Barrier(2)

        def retry(_):
            barrier.wait(timeout=5)
            return self.sandbox.call("apply_change", {
                "order_id": "ORD-001", "quote_id": quote["quote_id"], "idempotency_key": "shared-concurrent-key",
            })

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(retry, range(2)))
        self.assertTrue(all(result["ok"] for result in results), results)
        self.assertEqual(results[0]["data"]["change_id"], results[1]["data"]["change_id"])
        self.assertEqual(sorted(result["data"]["idempotent_replay"] for result in results), [False, True])
        state = self.sandbox.snapshot()
        self.assertEqual(state["inventory"]["SKU-A"], 12)
        self.assertEqual(state["inventory"]["SKU-B"], 1)
        self.assertEqual(state["orders"]["ORD-001"]["version"], 2)
        self.assertEqual(len(state["changes"]), 1)
        self.assertEqual(len(state["requests"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
