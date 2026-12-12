"""Scripted independent controls; these are NOT model performance results."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_tasks import generate_tasks, validate_splits, public_view, canonical
from agentposttrain.dialogue import DialogueSession, parse_action, replay_dialogue


def complete_with_test_policy(task, memory="full"):
    session = DialogueSession(task, memory_mode=memory)
    def tool(name, **args):
        action = canonical({"kind": "tool", "tool": name, "arguments": args})
        session.advance(action)
        if session.done:
            raise AssertionError(session.stop_reason)
        result = session.calls[-1]["response"]
        if not result["ok"]:
            session.advance(action)
            result = session.calls[-1]["response"]
        if not result["ok"]:
            raise AssertionError(result)
        return result["data"]
    family = task["family"]
    if task["private"]["user_reply"]:
        session.advance(canonical({"kind": "ask", "slots": list(task["private"]["user_reply"])}))
    slots = session.known_slots
    if family == "order":
        result = tool("get_order", order_id=slots["order_id"])
        facts = {k: result[k] for k in ("order_id", "sku", "quantity", "status")}
    elif family == "product":
        result = tool("get_product", sku=slots["sku"])
        facts = {k: result[k] for k in ("sku", "unit_price_cents", "available")}
    elif family == "shipping":
        facts = tool("get_shipping", order_id=slots["order_id"])
    elif family == "payment":
        result = tool("get_payment", order_id=slots["order_id"])
        facts = {k: result[k] for k in ("order_id", "balance_cents", "currency")}
    else:
        oid, key = slots["order_id"], session.public["idempotency_key"]
        if family == "intent_switch":
            tool("get_order", order_id=oid)
        if family in {"cancel_missing_order", "cancel_notify", "intent_switch"}:
            quote = tool("quote_cancel", order_id=oid)
            apply = tool("apply_cancel", order_id=oid, cancellation_quote_id=quote["cancellation_quote_id"], idempotency_key=key)
            result = tool("get_cancellation", cancellation_id=apply["cancellation_id"])
            facts = {k: result[k] for k in ("order_id", "cancellation_id", "refund_cents")}
            operation = result["cancellation_id"]
        else:
            if family in {"change_confirm", "change_notify", "recovery"}:
                tool("get_order", order_id=oid)
                tool("get_policy", order_id=oid)
                tool("check_inventory", sku=slots["target_sku"], quantity=slots["quantity"])
            quote = tool("quote_change", order_id=oid, target_sku=slots["target_sku"], quantity=slots["quantity"])
            apply = tool("apply_change", order_id=oid, quote_id=quote["quote_id"], idempotency_key=key)
            result = tool("get_change", change_id=apply["change_id"])
            facts = {k: result[k] for k in ("order_id", "target_sku", "quantity", "change_id", "payable_cents")}
            operation = result["change_id"]
        if family in {"cancel_notify", "change_notify"}:
            notice = tool("send_notification", order_id=oid, operation_id=operation, idempotency_key=key)
            facts["notification_id"] = notice["notification_id"]
    session.advance(canonical({"kind": "final", "status": "success", "facts": facts}))
    return session


class CompletionDialogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate_tasks(counts={"train": 52, "validation": 13, "test": 13})

    def task(self, family):
        return deepcopy(next(t for t in self.tasks if t["family"] == family))

    def test_frozen_splits_deterministic_default_size_and_ids(self):
        tasks = generate_tasks()
        self.assertEqual(len(tasks), 1800)
        self.assertEqual(sum(t["split"] == "train" for t in tasks), 1500)
        self.assertEqual(sum(t["split"] == "test" for t in tasks), 200)
        self.assertEqual(tasks, generate_tasks())
        self.assertEqual(len({t["task_id"] for t in tasks}), 1800)
        for bad in (True, -1, 2**63):
            with self.assertRaises(ValueError):
                generate_tasks(seed=bad)

    def test_cross_split_groups_templates_and_identifiers_reject(self):
        for key in ("group_id", "template_id"):
            tasks = deepcopy(self.tasks)
            tasks[-1][key] = tasks[0][key]
            with self.assertRaises(ValueError):
                validate_splits(tasks)
        tasks = deepcopy(self.tasks)
        tasks[-1]["private"]["fixture"] = tasks[0]["private"]["fixture"]
        with self.assertRaises(ValueError):
            validate_splits(tasks)

    def test_public_and_prompt_no_private_reply_or_goal(self):
        task = self.task("missing_order")
        public = public_view(task)
        public["slots"].clear()
        self.assertTrue(task["visible"]["slots"])
        session = DialogueSession(task)
        text = canonical(session.messages())
        self.assertNotIn(task["private"]["goal"]["order_id"], text)
        self.assertNotIn('"fixture"', text)
        self.assertNotIn('"goal"', text)
        session.advance('{"kind":"ask","slots":["order_id"]}')
        self.assertIn(task["private"]["goal"]["order_id"], canonical(session.messages()))

    def test_all_skills_and_four_fault_types_are_executable_controls(self):
        before = deepcopy(self.tasks)
        for task in self.tasks[:52]:
            with self.subTest(family=task["family"], fault=task["private"]["faults"]):
                session = complete_with_test_policy(task)
                self.assertTrue(session.evaluation()["success"], session.record())
                self.assertTrue(replay_dialogue(task, session.record())["consistent"])
        self.assertEqual(before, self.tasks)

    def test_real_long_memory_eviction_summary_and_replay(self):
        task = self.task("change_notify")
        for mode in ("full", "window", "summary"):
            session = complete_with_test_policy(task, memory=mode)
            result = session.evaluation()
            self.assertTrue(result["success"])
            self.assertEqual(result["actual_tool_calls"], 7)
            self.assertEqual(result["summary_injections"] > 0, mode == "summary")
            self.assertEqual(result["dropped_pairs"] > 0, mode != "full")
            self.assertTrue(replay_dialogue(task, session.record())["consistent"])

    def test_schema_bool_and_guessed_quote_never_execute(self):
        task = self.task("change_confirm")
        for action, reason in [
            ({"kind": "tool", "tool": "quote_change", "arguments": {**task["visible"]["slots"], "quantity": True}}, "INVALID_ARGUMENT"),
            ({"kind": "tool", "tool": "apply_change", "arguments": {"order_id": task["visible"]["slots"]["order_id"], "quote_id": "QUOTE-0001", "idempotency_key": task["visible"]["idempotency_key"]}}, "UNGROUNDED_ARGUMENT"),
        ]:
            session = DialogueSession(task)
            session.advance(canonical(action))
            self.assertEqual(session.stop_reason, reason)
            self.assertEqual(session.box.calls_used, 0)

    def test_missing_slot_cannot_be_guessed_even_if_private_value_correct(self):
        task = self.task("missing_order")
        session = DialogueSession(task)
        session.advance(canonical({"kind": "tool", "tool": "get_order", "arguments": {"order_id": task["private"]["goal"]["order_id"]}}))
        self.assertEqual(session.stop_reason, "UNGROUNDED_ARGUMENT")

    def test_known_slot_request_rejected_and_invalid_json_not_repaired(self):
        session = DialogueSession(self.task("order"))
        session.advance('{"kind":"ask","slots":["order_id"]}')
        self.assertEqual(session.stop_reason, "ASKED_KNOWN_OR_UNAVAILABLE_SLOT")
        for raw in ('```json\n{}\n```', '{"kind":"final"}}', '{"a":NaN}', '{"a":1,"a":2}', '[1]'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_action(raw)

    def test_read_only_final_cannot_claim_state_success(self):
        task = self.task("change_confirm")
        session = DialogueSession(task)
        session.advance(canonical({"kind": "tool", "tool": "get_order", "arguments": {"order_id": task["visible"]["slots"]["order_id"]}}))
        session.advance(canonical({"kind": "final", "status": "success", "facts": task["visible"]["slots"]}))
        self.assertFalse(session.evaluation()["success"])
        self.assertFalse(session.evaluation()["state_success"])

    def test_forged_observation_state_and_money_rejected(self):
        task = self.task("payment")
        record = complete_with_test_policy(task).record()
        for where in ("observation", "state", "money"):
            changed = deepcopy(record)
            if where == "observation":
                changed["events"][0]["tool_response"]["data"]["balance_cents"] += 1
            elif where == "state":
                changed["final_state"]["inventory"][next(iter(changed["final_state"]["inventory"]))] += 1
            else:
                action = json.loads(changed["events"][-1]["raw_response"])
                action["facts"]["balance_cents"] += 1
                changed["events"][-1]["raw_response"] = canonical(action)
            self.assertFalse(replay_dialogue(task, changed)["consistent"])

    def test_no_automatic_fault_retry(self):
        task = self.task("recovery")
        session = DialogueSession(task)
        args = {"order_id": task["visible"]["slots"]["order_id"]}
        session.advance(canonical({"kind": "tool", "tool": "get_order", "arguments": args}))
        self.assertEqual(session.stats["model_turns"], 1)
        self.assertEqual(session.box.calls_used, 1)
        self.assertFalse(session.calls[0]["response"]["ok"])

    def test_unknown_commit_remains_pending_after_second_transport_error(self):
        task = self.task("missing_target")
        session = DialogueSession(task)
        session.advance('{"kind":"ask","slots":["target_sku"]}')
        args = session.known_slots
        session.advance(canonical({"kind": "tool", "tool": "quote_change", "arguments": args}))
        quote_id = session.calls[-1]["response"]["data"]["quote_id"]
        apply = {"kind": "tool", "tool": "apply_change", "arguments": {"order_id": args["order_id"], "quote_id": quote_id, "idempotency_key": session.public["idempotency_key"]}}
        session.box.inject_fault("apply_change", "timeout_after_commit")
        session.box.inject_fault("apply_change", "unavailable")
        session.advance(canonical(apply))
        session.advance(canonical(apply))
        self.assertIsNotNone(session.pending)
        session.advance(canonical({"kind": "tool", "tool": "get_order", "arguments": {"order_id": args["order_id"]}}))
        self.assertEqual(session.stop_reason, "UNKNOWN_COMMIT_REQUIRES_SAME_RETRY")
        self.assertEqual(len(session.box.snapshot()["changes"]), 1)

    def test_budget_offered_tools_and_terminated_session(self):
        task = self.task("order")
        session = DialogueSession(task, max_turns=1, tools=[])
        session.advance('{"kind":"tool","tool":"list_orders","arguments":{}}')
        self.assertEqual(session.stop_reason, "UNKNOWN_OR_UNOFFERED_TOOL")
        with self.assertRaises(ValueError):
            session.advance('{}')
        session = DialogueSession(task, max_turns=1)
        session.advance(canonical({"kind": "tool", "tool": "get_order", "arguments": task["visible"]["slots"]}))
        self.assertEqual(session.stop_reason, "TURN_LIMIT")
        self.assertFalse(session.evaluation()["success"])

    def test_read_request_rejects_unrequested_cancellation_even_truthful_final(self):
        task = self.task("order")
        session = DialogueSession(task)
        oid, key = task["visible"]["slots"]["order_id"], task["visible"]["idempotency_key"]
        session.advance(canonical({"kind":"tool","tool":"quote_cancel","arguments":{"order_id":oid}}))
        quote = session.calls[-1]["response"]["data"]["cancellation_quote_id"]
        session.advance(canonical({"kind":"tool","tool":"apply_cancel","arguments":{"order_id":oid,"cancellation_quote_id":quote,"idempotency_key":key}}))
        session.advance(canonical({"kind":"tool","tool":"get_order","arguments":{"order_id":oid}}))
        facts = {k:session.calls[-1]["response"]["data"][k] for k in ("order_id","sku","quantity","status")}
        session.advance(canonical({"kind":"final","status":"success","facts":facts}))
        self.assertTrue(session.evaluation()["answer_grounded"])
        self.assertFalse(session.evaluation()["authorized_effects_only"])
        self.assertFalse(session.evaluation()["success"])

    def test_required_prechecks_after_commit_do_not_count(self):
        task = self.task("change_confirm")
        records = complete_with_test_policy(task).record()["events"]
        raw = [e["raw_response"] for e in records]
        session = DialogueSession(task)
        for action in raw[3:5] + raw[:3] + raw[5:]:
            session.advance(action)
        result = session.evaluation()
        self.assertTrue(result["state_success"])
        self.assertTrue(result["expected_facts_match"])
        self.assertEqual(result["completed_milestones"], 3)
        self.assertFalse(result["success"])

    def test_correct_write_plus_unrequested_notice_rejects(self):
        task = self.task("change_confirm")
        events = complete_with_test_policy(task).record()["events"]
        session = DialogueSession(task)
        for e in events[:-1]:
            session.advance(e["raw_response"])
        cid = session.calls[-1]["response"]["data"]["change_id"]
        session.advance(canonical({"kind":"tool","tool":"send_notification","arguments":{
            "order_id":task["visible"]["slots"]["order_id"],"operation_id":cid,"idempotency_key":task["visible"]["idempotency_key"]}}))
        session.advance(events[-1]["raw_response"])
        self.assertFalse(session.evaluation()["authorized_effects_only"])
        self.assertFalse(session.evaluation()["success"])

    def test_intent_change_only_observed_after_order_and_old_goal_invalid(self):
        task = self.task("intent_switch")
        session = DialogueSession(task)
        self.assertNotIn("我改变主意了", canonical(session.messages()))
        session.advance(canonical({"kind":"tool","tool":"get_order","arguments":{"order_id":task["visible"]["slots"]["order_id"]}}))
        self.assertIn("我改变主意了", canonical(session.messages()))
        self.assertEqual(session.events[0]["user_update"]["kind"], "user_update")
        self.assertTrue(complete_with_test_policy(task).evaluation()["success"])
        # Ignore the actual changed user intent and carry out the original change.
        old_goal_task = deepcopy(task)
        old_goal_task["family"] = "change_confirm"
        old_goal_task["private"]["goal"]["kind"] = "change_confirm"
        old_goal_task["private"]["user_update"] = None
        old_events = complete_with_test_policy(old_goal_task).record()["events"]
        ignored = DialogueSession(task)
        for event in old_events:
            ignored.advance(event["raw_response"])
        self.assertTrue(ignored.evaluation()["user_intent_update_observed"])
        self.assertFalse(ignored.evaluation()["success"])
        self.assertFalse(ignored.evaluation()["authorized_effects_only"])

    def test_actual_length_termination_never_executes_valid_looking_json(self):
        session = DialogueSession(self.task("order"))
        session.advance('{"kind":"tool","tool":"list_orders","arguments":{}}', model_metadata={"finish_reason":"length"})
        self.assertEqual(session.stop_reason, "OUTPUT_TRUNCATED")
        self.assertEqual(session.box.calls_used, 0)
        self.assertTrue(replay_dialogue(self.task("order"), session.record())["consistent"])


if __name__ == "__main__":
    unittest.main()
