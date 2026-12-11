"""Independent business invariants for the fifteen-tool extension."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.commerce import CommerceSandbox
from agentposttrain.sandbox import Sandbox


class CommerceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads((ROOT / "data/samples/shop_state.json").read_text())
        self.box = CommerceSandbox(self.fixture)

    def call(self, name, **args):
        result = self.box.call(name, args)
        self.assertTrue(result["ok"], result)
        return result["data"]

    def cancel(self, oid="ORD-001", key="cancel-key"):
        quote = self.call("quote_cancel", order_id=oid)
        return self.call("apply_cancel", order_id=oid,
                         cancellation_quote_id=quote["cancellation_quote_id"], idempotency_key=key)

    def test_fifteen_independent_tools_legacy_six_unchanged(self):
        self.assertEqual(len(self.box.tool_schemas()), 15)
        self.assertEqual(len(Sandbox.tool_schemas()), 6)
        schemas = self.box.tool_schemas()
        schemas[0]["function"]["parameters"]["properties"].clear()
        self.assertTrue(self.box.tool_schemas()[0]["function"]["parameters"]["properties"])

    def test_read_queries_and_copies(self):
        orders = self.call("list_orders")
        products = self.call("list_products")
        self.assertEqual(len(orders["orders"]), 3)
        self.assertEqual(len(products["products"]), 3)
        self.assertEqual(self.call("get_product", sku="SKU-B")["unit_price_cents"], 1500)
        self.assertEqual(self.call("get_shipping", order_id="ORD-002")["shipping_status"], "in_transit")
        orders["orders"][0]["quantity"] = 99
        self.assertEqual(self.call("get_order", order_id="ORD-001")["quantity"], 2)

    def test_cancel_money_stock_confirmation_and_notification(self):
        result = self.cancel()
        self.assertEqual(result["refund_cents"], 2000)
        self.assertEqual(self.box.snapshot()["inventory"]["SKU-A"], 12)
        self.assertEqual(self.call("get_order", order_id="ORD-001")["version"], 2)
        self.assertEqual(self.call("get_cancellation", cancellation_id=result["cancellation_id"])["status"], "cancelled")
        self.assertEqual(self.call("get_payment", order_id="ORD-001")["balance_cents"], 0)
        self.assertEqual(self.call("get_shipping", order_id="ORD-001")["shipping_status"], "cancelled")
        notice = self.call("send_notification", order_id="ORD-001", operation_id=result["cancellation_id"], idempotency_key="notice")
        self.assertFalse(notice["external_delivery"])
        self.assertEqual(notice["status"], "recorded_locally")

    def test_change_then_cancel_refunds_actual_balance_including_fee(self):
        quote = self.call("quote_change", order_id="ORD-001", target_sku="SKU-B", quantity=2)
        change = self.call("apply_change", order_id="ORD-001", quote_id=quote["quote_id"], idempotency_key="change")
        self.assertEqual(change["payable_cents"], 1200)
        self.assertEqual(self.call("get_payment", order_id="ORD-001")["balance_cents"], 3200)
        self.assertEqual(self.cancel()["refund_cents"], 3200)
        self.assertEqual(self.box.snapshot()["inventory"], {"SKU-A": 12, "SKU-B": 3, "SKU-C": 0})

    def test_initial_cancelled_fixture_declares_full_initial_refund(self):
        self.fixture["orders"]["ORD-001"]["status"] = "cancelled"
        self.box = CommerceSandbox(self.fixture)
        payment = self.call("get_payment", order_id="ORD-001")
        self.assertEqual(payment["captured_cents"], 2000)
        self.assertEqual(payment["refunded_cents"], 2000)
        self.assertEqual(payment["balance_cents"], 0)

    def test_quote_bound_to_order_and_version(self):
        quote = self.call("quote_cancel", order_id="ORD-001")
        wrong = self.box.call("apply_cancel", {"order_id": "ORD-003", "cancellation_quote_id": quote["cancellation_quote_id"], "idempotency_key": "x"})
        self.assertEqual(wrong["error"]["code"], "QUOTE_ORDER_MISMATCH")
        cq = self.call("quote_change", order_id="ORD-001", target_sku="SKU-B", quantity=1)
        self.call("apply_change", order_id="ORD-001", quote_id=cq["quote_id"], idempotency_key="c")
        before = self.box.snapshot()
        stale = self.box.call("apply_cancel", {"order_id": "ORD-001", "cancellation_quote_id": quote["cancellation_quote_id"], "idempotency_key": "x"})
        self.assertEqual(stale["error"]["code"], "STALE_QUOTE")
        self.assertEqual(before, self.box.snapshot())

    def test_error_and_schema_rejections_never_change_state(self):
        for name, arguments, code in [
            ("quote_cancel", {"order_id": "ORD-002"}, "ORDER_NOT_CHANGEABLE"),
            ("get_product", {"sku": "UNKNOWN"}, "NOT_FOUND"),
            ("send_notification", {"order_id": "ORD-001", "operation_id": "CANCEL-0001", "idempotency_key": "x"}, "NOT_FOUND"),
            ("list_orders", {"customer_id": "a"}, "INVALID_ARGUMENT"),
            ("get_payment", {"order_id": True}, "INVALID_ARGUMENT"),
        ]:
            with self.subTest(name=name):
                before = self.box.snapshot()
                result = self.box.call(name, arguments)
                self.assertEqual(result["error"]["code"], code)
                self.assertEqual(before, self.box.snapshot())

    def test_response_loss_same_key_recovers_without_second_refund(self):
        quote = self.call("quote_cancel", order_id="ORD-001")
        args = dict(order_id="ORD-001", cancellation_quote_id=quote["cancellation_quote_id"], idempotency_key="x")
        self.box.inject_fault("apply_cancel", "timeout_after_commit")
        result = self.box.call("apply_cancel", args)
        self.assertEqual(result["error"]["code"], "EXECUTION_UNKNOWN")
        before = self.box.snapshot()
        recovered = self.box.call("apply_cancel", args)
        self.assertTrue(recovered["data"]["idempotent_replay"])
        self.assertEqual(before, self.box.snapshot())
        args["order_id"] = "ORD-003"
        self.assertEqual(self.box.call("apply_cancel", args)["error"]["code"], "IDEMPOTENCY_CONFLICT")

    def test_atomic_internal_error_and_all_faulted_reads(self):
        quote = self.call("quote_cancel", order_id="ORD-001")
        before = self.box.snapshot()
        self.box.inject_fault("apply_cancel", "internal_error")
        result = self.box.call("apply_cancel", dict(order_id="ORD-001", cancellation_quote_id=quote["cancellation_quote_id"], idempotency_key="x"))
        self.assertEqual(result["error"]["code"], "INTERNAL_ERROR")
        self.assertEqual(before, self.box.snapshot())
        for kind, code in [("timeout_before", "TOOL_TIMEOUT"), ("unavailable", "TOOL_UNAVAILABLE")]:
            self.box.inject_fault("list_products", kind)
            self.assertEqual(self.box.call("list_products", {})["error"]["code"], code)
            self.assertEqual(before, self.box.snapshot())

    def test_notification_replay_and_wrong_order(self):
        result = self.cancel()
        args = dict(order_id="ORD-001", operation_id=result["cancellation_id"], idempotency_key="notice")
        self.box.inject_fault("send_notification", "timeout_after_commit")
        self.assertEqual(self.box.call("send_notification", args)["error"]["code"], "EXECUTION_UNKNOWN")
        state = self.box.snapshot()
        self.assertTrue(self.box.call("send_notification", args)["data"]["idempotent_replay"])
        self.assertEqual(state, self.box.snapshot())
        args.update(order_id="ORD-003", idempotency_key="other")
        self.assertEqual(self.box.call("send_notification", args)["error"]["code"], "NOT_FOUND")

    def test_concurrent_same_quote_cancel_once(self):
        quote = self.call("quote_cancel", order_id="ORD-001")
        args = dict(order_id="ORD-001", cancellation_quote_id=quote["cancellation_quote_id"], idempotency_key="x")
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.box.call("apply_cancel", args), range(2)))
        self.assertTrue(all(r["ok"] for r in results))
        self.assertEqual(sum(r["data"]["idempotent_replay"] for r in results), 1)
        self.assertEqual(self.box.snapshot()["inventory"]["SKU-A"], 12)
        self.assertEqual(len(self.box.snapshot()["cancellations"]), 1)


if __name__ == "__main__":
    unittest.main()
