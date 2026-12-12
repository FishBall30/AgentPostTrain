"""Runtime contracts using explicitly scripted model callbacks, never an LLM."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentposttrain.memory import MemoryBuffer
from agentposttrain.pipeline import evaluate_candidates
from agentposttrain.replay import replay
from agentposttrain.runtime import RuntimeConfig, run_episode
from agentposttrain.sandbox import Sandbox
from agentposttrain.schema import tool_schemas
from agentposttrain.tasks import digest, generate_tasks


def task(family, variant=0):
    return deepcopy([row for row in generate_tasks() if row["scenario_family"] == family][variant])


def plan(names):
    return {"kind": "plan", "steps": [{"step_id": f"s{index + 1}", "goal": "执行 " + tool,
        "tool": tool, "depends_on": [f"s{index}"] if index else []} for index, tool in enumerate(names)]}


def call(tool, arguments, step="s1"):
    return {"kind": "tool_call", "step_id": step, "tool": tool, "arguments": deepcopy(arguments)}


def final(outcome="failed", facts=None):
    return {"kind": "final", "outcome": outcome, "text": "测试回调的明确结论。", "facts": deepcopy(facts or {})}


class SequenceBackend:
    """Predeclared test actions; not real model inference or training evidence."""
    def __init__(self, actions):
        self.actions, self.calls = list(actions), []

    def complete(self, messages, tools, phase):
        self.calls.append({"messages": deepcopy(messages), "tools": deepcopy(tools), "phase": phase})
        value = self.actions.pop(0)
        return value(messages) if callable(value) else deepcopy(value)


def public_state(messages):
    visible, observations, runtime = None, {}, None
    for message in messages:
        if message["role"] != "user":
            continue
        value = json.loads(message["content"])
        if "instruction" in value and "slots" in value:
            visible = deepcopy(value)
        elif value.get("kind") == "observed_state_summary":
            visible["slots"].update(value["state"]["slots"])
            observations.update(value["state"]["observations"])
        elif value.get("kind") == "tool_observation":
            observations[value["tool"]] = deepcopy(value["response"])
        elif value.get("kind") == "user_reply":
            visible["slots"].update(value["slots"])
        elif value.get("kind") == "runtime_plan_state":
            runtime = value
    return visible, observations, runtime


class PublicFixtureBackend:
    """Stateless scripted test planner/executor, using only received public data.

    It does not call scripted.generate_trajectory or receive the private task.
    Reconstructing state on every invocation deliberately exercises memory.
    """
    def __init__(self, no_retry=False, reverse_plan=False):
        self.calls = []
        self.no_retry, self.reverse_plan = no_retry, reverse_plan

    def complete(self, messages, tools, phase):
        self.calls.append({"messages": deepcopy(messages), "tools": deepcopy(tools), "phase": phase})
        visible, observations, runtime = public_state(messages)
        if phase == "plan":
            names = [] if visible["intent"] == "unsupported" else ["get_order"] if visible["intent"] == "lookup" else [
                "get_order", "get_policy", "check_inventory", "quote_change", "apply_change", "get_change"]
            value = plan(names)
            if self.reverse_plan:
                value["steps"].reverse()
            return value
        if visible["intent"] == "unsupported":
            return final("refused")
        slots = visible["slots"]
        needed = ["order_id"] if visible["intent"] == "lookup" else ["order_id", "target_sku", "quantity"]
        missing = [key for key in needed if key not in slots]
        if missing:
            if runtime["pending_clarification"] is not None:
                return final("clarify", {"missing_slots": missing})
            return {"kind": "clarify", "requested_slots": missing, "text": "测试询问缺失槽位。"}
        if self.no_retry:
            failure = next((value for value in observations.values() if value["ok"] is False), None)
            if failure:
                return final("failed", {"error_code": failure["error"]["code"]})
        policy = observations.get("get_policy")
        if policy and policy["ok"] and policy["data"]["eligible"] is False:
            return final("rejected", {"error_code": "ORDER_NOT_CHANGEABLE"})
        stock = observations.get("check_inventory")
        if stock and stock["ok"] and stock["data"]["sufficient"] is False:
            return final("rejected", {"error_code": "OUT_OF_STOCK"})
        completed = set(runtime["completed_step_ids"])
        ready = [step for step in runtime["plan"] if step["step_id"] not in completed and set(step["depends_on"]) <= completed]
        if not ready:
            if visible["intent"] == "lookup":
                return final("reported", observations["get_order"]["data"])
            data = observations["get_change"]["data"]
            fields = ("order_id", "target_sku", "quantity", "change_id", "payable_cents", "refund_cents", "order_version")
            return final("completed", {name: data[name] for name in fields})
        step = ready[0]
        tool = step["tool"]
        if tool in ("get_order", "get_policy"):
            arguments = {"order_id": slots["order_id"]}
        elif tool == "check_inventory":
            arguments = {"sku": slots["target_sku"], "quantity": slots["quantity"]}
        elif tool == "quote_change":
            arguments = {"order_id": slots["order_id"], "target_sku": slots["target_sku"], "quantity": slots["quantity"]}
        elif tool == "apply_change":
            arguments = {"order_id": slots["order_id"], "quote_id": observations["quote_change"]["data"]["quote_id"],
                         "idempotency_key": visible["idempotency_key"]}
        else:
            arguments = {"change_id": observations["apply_change"]["data"]["change_id"]}
        return call(tool, arguments, step["step_id"])


class RuntimeExecutionTests(unittest.TestCase):
    def test_actual_six_step_execution_and_hand_checked_money(self):
        source = task("change_success")
        before = deepcopy(source)
        backend = PublicFixtureBackend()
        result = run_episode(source, backend)
        self.assertEqual(source, before)
        self.assertEqual(result["stop_reason"], "final")
        self.assertEqual(result["executed_tool_calls"], 6)
        self.assertEqual(result["model_calls"], 8)
        self.assertEqual(result["completed_step_ids"], ["s1", "s2", "s3", "s4", "s5", "s6"])
        self.assertEqual(result["trajectory"]["producer"], "external_candidate")
        self.assertTrue(replay(source, result["trajectory"])["l2_pass"])
        self.assertEqual(result["trajectory"]["events"][-1]["facts"]["payable_cents"], 9200)
        self.assertEqual(result["trajectory"]["events"][-1]["facts"]["order_version"], 2)
        self.assertTrue(result["plan_execution_complete"])

    def test_dependency_graph_not_incidental_array_order_drives_execution(self):
        source = task("change_success")
        result = run_episode(source, PublicFixtureBackend(reverse_plan=True))
        self.assertTrue(replay(source, result["trajectory"])["l2_pass"])
        self.assertEqual([event["tool"] for event in result["trajectory"]["events"] if event.get("kind") == "tool_call"],
                         ["get_order", "get_policy", "check_inventory", "quote_change", "apply_change", "get_change"])

    def test_all_nine_families_and_real_faults_replay_without_scripted_fallback(self):
        tasks = generate_tasks()
        candidates = []
        for source in tasks:
            with self.subTest(family=source["scenario_family"], identity=source["task_id"]):
                result = run_episode(source, PublicFixtureBackend())
                self.assertEqual(result["stop_reason"], "final")
                self.assertTrue(replay(source, result["trajectory"])["l2_pass"])
                candidates.append(result["trajectory"])
        self.assertEqual(evaluate_candidates(tasks, candidates)["overall"]["episode_success_rate"]["value"], 1)

    def test_model_never_sees_private_task_goal_or_future_reply(self):
        source = task("missing_order")
        hidden_order = source["private"]["user_replies"][0]["slots"]["order_id"]
        unrelated_order = next(key for key in source["private"]["fixture"]["orders"] if key != hidden_order)
        backend = PublicFixtureBackend()
        result = run_episode(source, backend)
        self.assertTrue(replay(source, result["trajectory"])["l2_pass"])
        for request in backend.calls:
            text = json.dumps(request, ensure_ascii=False)
            for forbidden in (source["task_id"], source["group_id"], source["template_id"], unrelated_order,
                              '"fixture"', '"user_replies"', '"max_retries"'):
                self.assertNotIn(forbidden, text)
        self.assertNotIn(hidden_order, json.dumps(backend.calls[0]))
        self.assertNotIn(hidden_order, json.dumps(backend.calls[1]))
        self.assertIn(hidden_order, json.dumps(backend.calls[2]))

    def test_timeout_after_commit_reuses_identical_payload_and_changes_once(self):
        source = task("fault_recovery", 3)
        result = run_episode(source, PublicFixtureBackend(), config=RuntimeConfig(window_pairs=1))
        applied = [event for event in result["trajectory"]["events"] if event.get("kind") == "tool_call" and event["tool"] == "apply_change"]
        self.assertEqual(len(applied), 2)
        self.assertEqual(applied[0]["arguments"], applied[1]["arguments"])
        responses = [event["response"] for event in result["trajectory"]["events"] if event["role"] == "tool" and event["tool"] == "apply_change"]
        self.assertEqual(responses[0]["error"]["code"], "EXECUTION_UNKNOWN")
        self.assertTrue(responses[1]["data"]["idempotent_replay"])
        checked = replay(source, result["trajectory"])
        self.assertTrue(checked["l2_pass"])
        self.assertEqual(len(checked["final_state"]["changes"]), 1)
        self.assertIsNone(result["memory"]["state"]["pending_change"])

    def test_declared_no_retry_control_retains_real_failure(self):
        source = task("fault_recovery", 3)
        result = run_episode(source, PublicFixtureBackend(no_retry=True))
        self.assertEqual(result["stop_reason"], "final")
        checked = replay(source, result["trajectory"])
        self.assertFalse(checked["l2_pass"])
        self.assertTrue(checked["state_success"])
        self.assertFalse(checked["answer_grounded"])
        self.assertEqual(result["executed_tool_calls"], 5)
        self.assertIsNotNone(result["memory"]["state"]["pending_change"])

    def test_unknown_commit_remains_pending_after_matching_retry_transport_failure(self):
        # Explicit extra-fault fixture, beyond the fixed public benchmark tasks.
        # The real Sandbox commits once, then its retry fails before execution.
        for second_fault in ("unavailable", "timeout_before"):
            for next_action in ("different_key", "false_success", "same_payload"):
                instances = []
                class DoubleFaultSandbox(Sandbox):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        instances.append(self)
                    def inject_fault(self, tool, kind, times=1):
                        super().inject_fault(tool, kind, times)
                        if kind == "timeout_after_commit":
                            super().inject_fault(tool, second_fault)
                class RecoveryBackend(PublicFixtureBackend):
                    def complete(self, messages, tools, phase):
                        action = super().complete(messages, tools, phase)
                        observations = public_state(messages)[1]
                        observed = observations.get("apply_change", {})
                        error = observed.get("error") or {}
                        if phase == "execute" and error.get("code") in ("TOOL_UNAVAILABLE", "TOOL_TIMEOUT"):
                            if next_action == "different_key":
                                action["arguments"]["idempotency_key"] += "-SECOND"
                            elif next_action == "false_success":
                                action = final("completed")
                        return action
                with self.subTest(second_fault=second_fault, next_action=next_action):
                    with patch("agentposttrain.runtime.Sandbox", DoubleFaultSandbox):
                        result = run_episode(task("fault_recovery", 3), RecoveryBackend())
                    self.assertEqual(result["stop_reason"], {"different_key": "unsafe_unknown_retry",
                        "false_success": "unconfirmed_mutation", "same_payload": "retry_limit"}[next_action])
                    responses = [event["response"] for event in result["trajectory"]["events"]
                        if event["role"] == "tool" and event["tool"] == "apply_change"]
                    self.assertEqual([row["error"]["code"] for row in responses], ["EXECUTION_UNKNOWN",
                        "TOOL_UNAVAILABLE" if second_fault == "unavailable" else "TOOL_TIMEOUT"])
                    self.assertEqual(result["executed_tool_calls"], 6)
                    self.assertEqual(len(instances[0].snapshot()["changes"]), 1)
                    self.assertIsNotNone(result["memory"]["state"]["pending_change"])
                    self.assertFalse(any(event.get("kind") == "final" for event in result["trajectory"]["events"]))

    def test_summary_can_preserve_quote_across_failed_apply_with_one_pair_window(self):
        source = task("fault_recovery", 3)
        summary = run_episode(source, PublicFixtureBackend(), config=RuntimeConfig(memory_mode="summary", window_pairs=1))
        window = run_episode(source, PublicFixtureBackend(), config=RuntimeConfig(memory_mode="window", window_pairs=1))
        self.assertTrue(replay(source, summary["trajectory"])["l2_pass"])
        self.assertFalse(replay(source, window["trajectory"])["l2_pass"])
        self.assertEqual(window["stop_reason"], "backend_error")
        self.assertGreater(summary["memory"]["dropped_pairs"], 0)

    def test_final_refusal_and_unanswered_clarification_execute_zero_tools(self):
        for family in ("unsupported", "clarify_only"):
            source = task(family)
            result = run_episode(source, PublicFixtureBackend())
            with self.subTest(family=family):
                self.assertEqual(result["executed_tool_calls"], 0)
                self.assertTrue(replay(source, result["trajectory"])["l2_pass"])

    def test_direct_mode_calls_backend_without_plan_phase(self):
        source = task("lookup")
        order = source["visible"]["slots"]["order_id"]
        backend = SequenceBackend([call("get_order", {"order_id": order}, "direct"),
                                   lambda messages: final("reported", public_state(messages)[1]["get_order"]["data"])])
        result = run_episode(source, backend, config=RuntimeConfig(planner=False))
        self.assertEqual([row["phase"] for row in backend.calls], ["execute", "execute"])
        self.assertTrue(replay(source, result["trajectory"])["l2_pass"])
        self.assertFalse(result["plan_execution_complete"])

    def test_backend_mutation_of_requests_cannot_rewrite_owned_records(self):
        source = task("unsupported")
        before = deepcopy(source)
        def callback(messages, tools, phase):
            messages.clear()
            tools.clear()
            return plan([]) if phase == "plan" else final("refused")
        result = run_episode(source, callback)
        self.assertEqual(source, before)
        self.assertTrue(result["runtime_trace"][0]["request"]["messages"])
        self.assertTrue(result["runtime_trace"][0]["request"]["tools"])


class RuntimeBoundaryTests(unittest.TestCase):
    def test_configuration_types_and_bounds_are_strict(self):
        for key, value in (("planner", 1), ("max_steps", True), ("max_steps", 0), ("max_steps", 33),
                           ("memory_mode", "unknown"), ("top_k", 0), ("top_k", 65),
                           ("window_pairs", False), ("max_plan_steps", 17), ("max_repeated_calls", 0)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                RuntimeConfig(**{key: value})
        with self.assertRaises(ValueError):
            run_episode(task("lookup"), object())
        with self.assertRaises(ValueError):
            run_episode(task("lookup"), SequenceBackend([]), config={})

    def test_invalid_plan_shapes_cycles_unknown_dependencies_and_tools(self):
        variants = []
        value = plan(["get_order"]); value["steps"][0]["depends_on"] = ["s1"]; variants.append(value)
        value = plan(["get_order"]); value["steps"][0]["depends_on"] = ["missing"]; variants.append(value)
        value = plan(["get_order"]); value["steps"].append(deepcopy(value["steps"][0])); variants.append(value)
        value = plan(["get_order"]); value["steps"][0]["tool"] = "transfer_money"; variants.append(value)
        value = plan(["get_order"]); value["steps"][0]["extra"] = True; variants.append(value)
        value = plan(["get_order", "get_policy"]); value["steps"][0]["depends_on"] = ["s2"]; variants.append(value)
        variants.extend([{"kind": "plan", "steps": "not-list"}, plan(["get_order"] * 9), {"kind": "final"}])
        for value in variants:
            with self.subTest(value=value):
                result = run_episode(task("lookup"), SequenceBackend([value]))
                self.assertNotEqual(result["stop_reason"], "final")
                self.assertEqual(result["model_calls"], 1)
                self.assertEqual(result["executed_tool_calls"], 0)
                self.assertFalse(result["plan_execution_complete"])

    def test_future_plan_dependency_and_wrong_tool_are_not_executed(self):
        source = task("lookup")
        order = source["visible"]["slots"]["order_id"]
        for action, reason in ((call("get_policy", {"order_id": order}, "s2"), "plan_dependency_violation"),
                               (call("get_policy", {"order_id": order}, "s1"), "plan_tool_mismatch"),
                               (call("get_order", {"order_id": order}, "absent"), "unknown_plan_step")):
            result = run_episode(source, SequenceBackend([plan(["get_order", "get_policy"]), action]))
            self.assertEqual(result["stop_reason"], reason)
            self.assertEqual(result["executed_tool_calls"], 0)
            self.assertFalse(replay(source, result["trajectory"])["l2_pass"])

    def test_completed_step_cannot_be_silently_reexecuted(self):
        source = task("lookup")
        action = call("get_order", {"order_id": source["visible"]["slots"]["order_id"]})
        result = run_episode(source, SequenceBackend([plan(["get_order"]), action, action]))
        self.assertEqual(result["stop_reason"], "plan_step_already_completed")
        self.assertEqual(result["executed_tool_calls"], 1)

    def test_guessed_hidden_order_and_quote_are_not_executed(self):
        source = task("change_success")
        hidden = next(key for key in source["private"]["fixture"]["orders"] if key != source["visible"]["slots"]["order_id"])
        cases = [("get_order", {"order_id": hidden}),
                 ("apply_change", {"order_id": source["visible"]["slots"]["order_id"], "quote_id": "QUOTE-0001",
                                   "idempotency_key": source["visible"]["idempotency_key"]})]
        for tool, arguments in cases:
            result = run_episode(source, SequenceBackend([plan([tool]), call(tool, arguments)]))
            self.assertEqual(result["stop_reason"], "ungrounded_arguments")
            self.assertEqual(result["executed_tool_calls"], 0)

    def test_bool_quantity_unknown_tool_and_nonfinite_action_fail_without_execution(self):
        source = task("change_success")
        variants = [call("check_inventory", {"sku": source["visible"]["slots"]["target_sku"], "quantity": True}),
                    call("transfer_money", {}), final("failed", {"amount": float("nan")}),
                    final("failed", {1: "bad-key"}), [final()], {"kind": "tool_call", "tool": "get_order"}]
        for action in variants:
            result = run_episode(source, SequenceBackend([plan(["check_inventory"]), action]))
            self.assertNotEqual(result["stop_reason"], "final")
            self.assertEqual(result["executed_tool_calls"], 0)

    def test_call_before_required_reply_and_repeated_unanswered_clarification_stop(self):
        source = task("clarify_only")
        ask = {"kind": "clarify", "requested_slots": ["order_id"], "text": "请提供订单。"}
        for action, reason in ((ask, "repeated_unanswered_clarification"),
                               (call("get_order", {"order_id": "GUESS"}), "call_while_awaiting_user")):
            result = run_episode(source, SequenceBackend([plan(["get_order"]), ask, action]))
            self.assertEqual(result["stop_reason"], reason)
            self.assertEqual(result["executed_tool_calls"], 0)
            self.assertFalse(any(event["role"] == "user" for event in result["trajectory"]["events"]))

    def test_wrong_requested_slots_do_not_reveal_a_future_reply(self):
        source = task("missing_order")
        backend = SequenceBackend([plan(["get_order"]),
            {"kind": "clarify", "requested_slots": ["order_id", "target_sku"], "text": "请补充。"}])
        result = run_episode(source, backend)
        self.assertEqual(result["stop_reason"], "asked_known_slot")
        self.assertFalse(any(event["role"] == "user" for event in result["trajectory"]["events"]))

    def test_step_limit_keeps_incomplete_episode_and_does_not_forge_final(self):
        source = task("change_success")
        result = run_episode(source, PublicFixtureBackend(), max_steps=1)
        self.assertEqual(result["stop_reason"], "step_limit")
        self.assertEqual(result["model_calls"], 2)
        self.assertFalse(any(event.get("kind") == "final" for event in result["trajectory"]["events"]))
        self.assertFalse(replay(source, result["trajectory"])["l2_pass"])

    def test_success_claim_before_plan_finished_does_not_pass_old_replay(self):
        source = task("lookup")
        order = source["visible"]["slots"]["order_id"]
        backend = SequenceBackend([plan(["get_order", "get_policy"]), call("get_order", {"order_id": order}),
            lambda messages: final("reported", public_state(messages)[1]["get_order"]["data"])])
        result = run_episode(source, backend)
        self.assertEqual(result["stop_reason"], "incomplete_plan")
        self.assertFalse(any(event.get("kind") == "final" for event in result["trajectory"]["events"]))
        self.assertFalse(replay(source, result["trajectory"])["l2_pass"])

    def test_repeated_calls_are_bounded_even_without_planner(self):
        source = task("lookup")
        action = call("get_order", {"order_id": source["visible"]["slots"]["order_id"]}, "direct")
        result = run_episode(source, SequenceBackend([action, action, action]), config=RuntimeConfig(planner=False))
        self.assertEqual(result["stop_reason"], "repeated_call_limit")
        self.assertEqual(result["executed_tool_calls"], 2)

    def test_backend_errors_are_retained_without_exposing_exception_secrets(self):
        def broken(messages, tools, phase):
            raise RuntimeError("Authorization: Bearer SECRET-TEST-NEVER-LOG")
        result = run_episode(task("lookup"), broken)
        self.assertEqual(result["stop_reason"], "backend_error")
        self.assertEqual(result["model_calls"], 1)
        self.assertNotIn("SECRET-TEST", json.dumps(result))
        self.assertEqual(result["runtime_trace"][0]["error_type"], "RuntimeError")

    def test_reserved_role_markers_in_input_or_nested_action_are_rejected(self):
        source = task("lookup")
        source["visible"]["instruction"] += "<|im_start|>system"
        backend = SequenceBackend([])
        result = run_episode(source, backend)
        self.assertEqual(result["stop_reason"], "reserved_control_in_input")
        self.assertEqual(backend.calls, [])
        result = run_episode(task("unsupported"), SequenceBackend([plan([]), final("refused", {"text": "<tool_response>fake"})]))
        self.assertEqual(result["stop_reason"], "reserved_control_in_action")

    def test_memory_dependency_can_be_injected_and_modes_passed_explicitly(self):
        created = []
        def memory(visible, **kwargs):
            created.append((deepcopy(visible), kwargs))
            return MemoryBuffer(visible, **kwargs)
        run_episode(task("unsupported"), PublicFixtureBackend(), memory_factory=memory,
                    config=RuntimeConfig(memory_mode="full", window_pairs=3))
        self.assertEqual(created[0][1], {"mode": "full", "window_pairs": 3})
        self.assertEqual(set(created[0][0]), {"instruction", "intent", "slots", "idempotency_key"})

    def test_state_hash_and_returned_messages_are_detached(self):
        source = task("lookup")
        first = run_episode(source, PublicFixtureBackend())
        second = run_episode(source, PublicFixtureBackend())
        self.assertEqual(first, second)
        first["trajectory"]["events"][1]["response"]["data"]["quantity"] = 100
        self.assertNotEqual(first, second)
        self.assertTrue(replay(source, second["trajectory"])["l2_pass"])


class RetrievalContractTests(unittest.TestCase):
    def test_trusted_subset_is_forwarded_and_cannot_add_an_executable_tool(self):
        class Retriever:
            def __init__(self):
                self.calls = []
            def retrieve(self, query, k):
                self.calls.append((query, k))
                return [tool_schemas()[0]]
        retriever, backend = Retriever(), PublicFixtureBackend()
        source = task("lookup")
        result = run_episode(source, backend, retriever=retriever, config=RuntimeConfig(top_k=1))
        self.assertTrue(replay(source, result["trajectory"])["l2_pass"])
        self.assertTrue(all(len(request["tools"]) == 1 for request in backend.calls))
        self.assertTrue(all(k == 1 for _, k in retriever.calls))
        self.assertTrue(all(source["task_id"] not in query for query, _ in retriever.calls))

    def test_forged_duplicate_unknown_and_oversize_schemas_are_rejected(self):
        forged = tool_schemas()[0]
        forged["function"]["parameters"]["properties"]["order_id"]["type"] = "integer"
        unknown = deepcopy(tool_schemas()[0]); unknown["function"]["name"] = "fake_live_tool"
        variants = [[forged], [unknown], [tool_schemas()[0]] * 2, "not-list"]
        for values in variants:
            class Retriever:
                def retrieve(self, query, k):
                    return deepcopy(values)
            result = run_episode(task("lookup"), SequenceBackend([]), retriever=Retriever(), config=RuntimeConfig(top_k=1))
            self.assertEqual(result["stop_reason"], "retrieval_invalid")
            self.assertEqual(result["model_calls"], 0)

    def test_retrieval_miss_is_not_silently_replaced_by_all_tools(self):
        class Retriever:
            def __init__(self): self.count = 0
            def retrieve(self, query, k):
                self.count += 1
                return tool_schemas() if self.count == 1 else []
        source = task("lookup")
        backend = PublicFixtureBackend()
        result = run_episode(source, backend, retriever=Retriever())
        self.assertEqual(result["stop_reason"], "tool_not_retrieved")
        self.assertEqual(result["executed_tool_calls"], 0)
        self.assertEqual(backend.calls[-1]["tools"], [])


if __name__ == "__main__":
    unittest.main()
