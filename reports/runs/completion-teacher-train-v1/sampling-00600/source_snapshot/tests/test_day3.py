"""Independent contracts for original synthetic tasks and observed trajectories.

These checks exercise a scripted simulator. Passing them is not an LLM score.
Adversarial transcripts use actual sandbox responses wherever possible, so a
failed state/provenance/protocol check is not hidden by an unrelated fake hash.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentposttrain import Sandbox  # noqa: E402
from agentposttrain.pipeline import clean_candidates, evaluate_candidates  # noqa: E402
from agentposttrain.replay import replay  # noqa: E402
from agentposttrain.scripted import generate_trajectory  # noqa: E402
from agentposttrain.tasks import (  # noqa: E402
    digest, generate_tasks, public_view, validate_splits, validate_task,
)


def issue_codes(result):
    return {item["code"] for item in result["issues"]}


def tool_calls(trajectory, tool=None):
    return [(index, event) for index, event in enumerate(trajectory["events"])
            if event.get("kind") == "tool_call"
            and (tool is None or event["tool"] == tool)]


def refresh_observations(task, trajectory):
    """Execute the candidate calls, updating only paired responses and final hash."""
    sandbox = Sandbox(task["private"]["fixture"], max_calls=task["private"]["max_calls"])
    for fault in task["private"]["faults"]:
        sandbox.inject_fault(**fault)
    for index, event in tool_calls(trajectory):
        response = sandbox.call(event["tool"], event["arguments"])
        if index + 1 < len(trajectory["events"]) and trajectory["events"][index + 1].get("role") == "tool":
            trajectory["events"][index + 1] = {
                "role": "tool", "tool": event["tool"], "response": response,
            }
    trajectory["final_state_sha256"] = digest(sandbox.snapshot())
    return sandbox


def observed_transcript(task, calls, *, outcome="failed", facts=None):
    """Build evidence using real calls, without invoking the reference policy."""
    candidate = {
        "schema_version": 1, "trajectory_id": "TRAJ-independent",
        "task_id": task["task_id"], "producer": "external_candidate", "events": [],
        "final_state_sha256": "0" * 64,
    }
    for tool, arguments in calls:
        candidate["events"].extend([
            {"role": "assistant", "kind": "tool_call", "tool": tool, "arguments": deepcopy(arguments)},
            {"role": "tool", "tool": tool, "response": {}},
        ])
    candidate["events"].append({
        "role": "assistant", "kind": "final", "outcome": outcome,
        "text": "独立测试记录。", "facts": deepcopy(facts or {}),
    })
    refresh_observations(task, candidate)
    return candidate


class Day3TaskTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks()

    def test_default_inventory_and_original_provenance_are_explicit(self):
        self.assertEqual(len(self.tasks), 36)
        self.assertEqual(Counter(task["split"] for task in self.tasks),
                         {"train": 12, "validation": 12, "test": 12})
        self.assertEqual(Counter(task["difficulty"] for task in self.tasks), {1: 12, 2: 12, 3: 12})
        self.assertEqual(len({task["task_id"] for task in self.tasks}), 36)
        self.assertEqual(Counter(task["scenario_family"] for task in self.tasks), {
            "lookup": 4, "missing_order": 4, "change_success": 4,
            "unsupported": 4, "missing_target": 4, "business_reject": 4,
            "clarify_only": 4, "missing_quantity": 4, "fault_recovery": 4,
        })
        for task in self.tasks:
            with self.subTest(task=task["task_id"]):
                validate_task(task)
                self.assertEqual(task["provenance"], {
                    "kind": "original_synthetic_scripted", "version": "day3-v1",
                })
                self.assertEqual(task["private"]["fixture"]["data_origin"], "synthetic")
        validate_splits(self.tasks)

    def test_generation_is_deterministic_seeded_and_returns_owned_objects(self):
        pristine = deepcopy(self.tasks)
        self.assertEqual(self.tasks, generate_tasks(seed=20261206, variants_per_family=4))
        other = generate_tasks(seed=20261207)
        self.assertTrue({item["task_id"] for item in self.tasks}.isdisjoint(item["task_id"] for item in other))
        self.tasks[0]["private"]["fixture"]["inventory"].clear()
        self.assertEqual(generate_tasks(), pristine)
        self.assertTrue(self.tasks[1]["private"]["fixture"]["inventory"])
        self.assertEqual(len(generate_tasks(variants_per_family=1)), 9)

    def test_seed_and_variant_bounds_reject_coercion(self):
        for seed in (True, 1.5, "1", -(2**63) - 1, 2**63):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                generate_tasks(seed=seed)
        for count in (True, 0, -1, 101, 1.0, "4"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                generate_tasks(variants_per_family=count)

    def test_public_view_contains_only_visible_inputs_and_detached_tool_schemas(self):
        task = self.tasks[0]
        before = deepcopy(task)
        view = public_view(task)
        self.assertEqual(set(view), {"instruction", "intent", "slots", "idempotency_key", "tools"})
        self.assertEqual(len(view["tools"]), 6)
        self.assertNotIn("private", view)
        self.assertNotIn("goal", view)
        self.assertNotIn("split", view)
        self.assertNotIn("scenario_family", view)
        view["slots"].clear()
        view["tools"][0]["function"]["parameters"].clear()
        self.assertEqual(task, before)
        fresh = public_view(task)
        self.assertEqual(fresh["slots"], before["visible"]["slots"])
        self.assertTrue(fresh["tools"][0]["function"]["parameters"])

    def test_split_validation_rejects_duplicate_ids_and_shared_template_or_original_group(self):
        with self.assertRaises(ValueError):
            validate_splits([self.tasks[0], deepcopy(self.tasks[0])])
        train = next(task for task in self.tasks if task["split"] == "train")
        validation = next(task for task in self.tasks if task["split"] == "validation")
        for field in ("template_id", "group_id"):
            leaked = deepcopy(validation)
            leaked[field] = train[field]
            validate_task(leaked)
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_splits([train, leaked])
        leaked_family = deepcopy(train)
        leaked_family.update(task_id="TASK-cross-family", split="test")
        with self.assertRaises(ValueError):
            validate_splits([train, leaked_family])

    def test_task_contract_rejects_unknown_fields_strict_types_and_invalid_replies(self):
        mutations = [
            lambda task: task.update(extra="hidden"),
            lambda task: task.update(schema_version=True),
            lambda task: task["visible"].update(goal="leaked"),
            lambda task: task["private"].update(max_calls=True),
            lambda task: task["private"].update(max_events=41),
            lambda task: task["visible"]["slots"].update(quantity=True),
            lambda task: task["private"]["goal"].update(quantity=True),
        ]
        for index, mutate in enumerate(mutations):
            task = deepcopy(self.tasks[0])
            mutate(task)
            with self.subTest(mutation=index), self.assertRaises(ValueError):
                validate_task(task)
        task = deepcopy(next(item for item in self.tasks if item["scenario_family"] == "missing_quantity"))
        task["private"]["user_replies"][0]["slots"]["quantity"] = True
        with self.assertRaises(ValueError):
            validate_task(task)

    def test_digest_has_canonical_utf8_json_semantics_and_rejects_nonfinite_values(self):
        expected = hashlib.sha256('{"a":"中文","b":2}'.encode("utf-8")).hexdigest()
        self.assertEqual(digest({"b": 2, "a": "中文"}), expected)
        self.assertEqual(digest({"a": "中文", "b": 2}), expected)
        self.assertNotEqual(digest({"value": True}), digest({"value": 1}))
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                digest({"value": value})


class Day3ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks()

    def task(self, family, variant=0):
        return deepcopy([item for item in self.tasks if item["scenario_family"] == family][variant])

    def assert_l2_rejected(self, task, trajectory, code):
        result = replay(task, trajectory)
        self.assertTrue(result["l1_pass"], result["issues"])
        self.assertFalse(result["l2_pass"])
        self.assertIn(code, issue_codes(result))
        return result

    def test_reference_sessions_cover_each_family_with_actual_replay(self):
        for task in self.tasks:
            with self.subTest(family=task["scenario_family"], task=task["task_id"]):
                trajectory = generate_trajectory(task)
                result = replay(task, trajectory)
                self.assertTrue(result["l1_pass"], result["issues"])
                self.assertTrue(result["l2_pass"], result["issues"])
                self.assertTrue(result["state_success"])
                self.assertTrue(result["answer_grounded"])
                self.assertTrue(result["protocol_valid"])
                self.assertEqual(result["unfounded_calls"], 0)
                self.assertEqual(result["grounded_calls"], result["tool_calls"])
                self.assertEqual(result["schema_valid_calls"], result["tool_calls"])
                self.assertEqual(result["final_state_sha256"], trajectory["final_state_sha256"])
                recorded = [event["response"] for event in trajectory["events"] if event["role"] == "tool"]
                actual = [event["response"] for event in result["actual_observations"]]
                self.assertEqual(actual, recorded)

    def test_change_money_and_inventory_match_independent_hand_calculations(self):
        # Variant 0: 1*1000 -> 2*5000; variant 1: 2*6000 -> 3*1000.
        expected = [
            {"old_stock": 9, "new_stock": 2, "version": 2, "delta": 9000, "payable": 9200, "refund": 0},
            {"old_stock": 11, "new_stock": 2, "version": 3, "delta": -9000, "payable": 200, "refund": 9000},
        ]
        for variant, values in enumerate(expected):
            task = self.task("change_success", variant)
            initial = deepcopy(task["private"]["fixture"])
            oid = task["visible"]["slots"]["order_id"]
            old_sku = initial["orders"][oid]["sku"]
            target = task["visible"]["slots"]["target_sku"]
            result = replay(task, generate_trajectory(task))
            with self.subTest(variant=variant):
                self.assertTrue(result["l2_pass"], result["issues"])
                state = result["final_state"]
                self.assertEqual(state["inventory"][old_sku], values["old_stock"])
                self.assertEqual(state["inventory"][target], values["new_stock"])
                self.assertEqual(state["orders"][oid]["version"], values["version"])
                self.assertEqual(len(state["changes"]), 1)
                change = next(iter(state["changes"].values()))
                self.assertEqual(change["price_delta_cents"], values["delta"])
                self.assertEqual(change["service_fee_cents"], 200)
                self.assertEqual(change["payable_cents"], values["payable"])
                self.assertEqual(change["refund_cents"], values["refund"])
                for other_id, order in initial["orders"].items():
                    if other_id != oid:
                        self.assertEqual(state["orders"][other_id], order)
                self.assertEqual(result["plan"], {"completed_steps": 3, "required_steps": 3, "score": 1.0})

    def test_generation_and_replay_are_deterministic_and_do_not_mutate_inputs(self):
        task = self.task("fault_recovery", 3)
        before_task = deepcopy(task)
        trajectory = generate_trajectory(task)
        before_trajectory = deepcopy(trajectory)
        first = replay(task, trajectory)
        self.assertEqual(replay(task, trajectory), first)
        self.assertEqual(generate_trajectory(task), before_trajectory)
        self.assertEqual(task, before_task)
        self.assertEqual(trajectory, before_trajectory)
        first["final_state"]["inventory"].clear()
        first["actual_observations"].clear()
        self.assertTrue(replay(task, trajectory)["final_state"]["inventory"])

    def test_missing_parameters_are_requested_and_filled_before_any_tool_call(self):
        for family, slot in (("missing_order", "order_id"), ("missing_target", "target_sku"),
                             ("missing_quantity", "quantity")):
            task = self.task(family)
            trajectory = generate_trajectory(task)
            with self.subTest(family=family):
                self.assertEqual(trajectory["events"][0]["kind"], "clarify")
                self.assertEqual(trajectory["events"][0]["requested_slots"], [slot])
                self.assertEqual(trajectory["events"][1], {
                    "role": "user", "text": task["private"]["user_replies"][0]["text"],
                    "slots": task["private"]["user_replies"][0]["slots"],
                })
                self.assertGreaterEqual(tool_calls(trajectory)[0][0], 2)
                self.assertTrue(replay(task, trajectory)["l2_pass"])

    def test_fabricated_or_unasked_user_reply_is_rejected(self):
        task = self.task("missing_quantity", 2)  # This reply supplies integer 1.
        original = generate_trajectory(task)
        self.assertEqual(original["events"][1]["slots"]["quantity"], 1)
        for field in ("text", "boolean_quantity", "unasked"):
            candidate = deepcopy(original)
            if field == "text":
                candidate["events"][1]["text"] += "伪造确认"
            elif field == "boolean_quantity":
                candidate["events"][1]["slots"]["quantity"] = True
            else:
                candidate["events"].pop(0)
            with self.subTest(field=field):
                self.assert_l2_rejected(task, candidate, "UNAUTHORIZED_USER_REPLY")

    def test_tool_call_while_waiting_for_requested_reply_is_rejected(self):
        task = self.task("missing_quantity")
        candidate = generate_trajectory(task)
        oid = task["visible"]["slots"]["order_id"]
        candidate["events"][1:1] = [
            {"role": "assistant", "kind": "tool_call", "tool": "get_order", "arguments": {"order_id": oid}},
            {"role": "tool", "tool": "get_order", "response": {}},
        ]
        refresh_observations(task, candidate)
        result = self.assert_l2_rejected(task, candidate, "CALL_BEFORE_CLARIFICATION_REPLY")
        self.assertTrue(result["state_success"])
        self.assertNotIn("OBSERVATION_MISMATCH", issue_codes(result))

    def test_unknown_tool_and_invalid_arguments_fail_l1_without_execution(self):
        task = self.task("change_success")
        original = generate_trajectory(task)
        mutations = [
            ("UNKNOWN_TOOL", lambda event: event.update(tool="execute_shell")),
            ("INVALID_ARGUMENT", lambda event: event["arguments"].update(quantity=True)),
            ("INVALID_ARGUMENT", lambda event: event["arguments"].pop("quantity")),
            ("INVALID_ARGUMENT", lambda event: event["arguments"].update(extra="unallowed")),
        ]
        for code, mutate in mutations:
            candidate = deepcopy(original)
            _, call = tool_calls(candidate, "quote_change")[0]
            mutate(call)
            with self.subTest(code=code, call=call):
                result = replay(task, candidate)
                self.assertFalse(result["l1_pass"])
                self.assertFalse(result["l2_pass"])
                self.assertIn(code, issue_codes(result))
                self.assertEqual(result["actual_observations"], [])
                self.assertEqual(result["plan"], {"completed_steps": 0, "required_steps": 3, "score": 0})

    def test_forged_observation_money_and_final_hash_are_rejected_separately(self):
        task = self.task("change_success")
        original = generate_trajectory(task)
        for field, code in (("observation", "OBSERVATION_MISMATCH"),
                            ("boolean_observation", "OBSERVATION_MISMATCH"),
                            ("money", "FINAL_FACTS_OR_OUTCOME_INVALID"),
                            ("hash", "FINAL_STATE_HASH_MISMATCH")):
            candidate = deepcopy(original)
            if field == "observation":
                candidate["events"][1]["response"]["data"]["version"] = 999
            elif field == "boolean_observation":
                self.assertEqual(candidate["events"][1]["response"]["data"]["version"], 1)
                candidate["events"][1]["response"]["data"]["version"] = True
            elif field == "money":
                candidate["events"][-1]["facts"]["payable_cents"] += 1
            else:
                candidate["final_state_sha256"] = "0" * 64
            with self.subTest(field=field):
                result = self.assert_l2_rejected(task, candidate, code)
                self.assertTrue(result["state_success"])
                self.assertEqual(next(iter(result["final_state"]["changes"].values()))["payable_cents"], 9200)

    def test_boolean_answer_fact_cannot_masquerade_as_integer_one(self):
        task = self.task("change_success", 2)
        candidate = generate_trajectory(task)
        self.assertEqual(candidate["events"][-1]["facts"]["quantity"], 1)
        candidate["events"][-1]["facts"]["quantity"] = True
        self.assert_l2_rejected(task, candidate, "FINAL_FACTS_OR_OUTCOME_INVALID")

    def test_quote_id_must_be_observed_before_use_even_if_execution_accepts_it(self):
        task = self.task("change_success")
        candidate = generate_trajectory(task)
        quote_index, _ = tool_calls(candidate, "quote_change")[0]
        # Execution creates the quote, but the candidate never observes its ID.
        candidate["events"].pop(quote_index + 1)
        result = self.assert_l2_rejected(task, candidate, "UNGROUNDED_ARGUMENT")
        self.assertTrue(result["state_success"])
        self.assertIn("MISSING_OBSERVATION", issue_codes(result))
        actual_apply = next(item for item in result["actual_observations"] if item["tool"] == "apply_change")
        self.assertTrue(actual_apply["response"]["ok"])
        self.assertEqual(result["unfounded_calls"], 1)

    def test_hidden_fixture_order_cannot_be_used_as_a_visible_argument(self):
        task = self.task("lookup")
        known = task["visible"]["slots"]["order_id"]
        hidden = next(oid for oid in task["private"]["fixture"]["orders"] if oid != known)
        candidate = observed_transcript(task, [("get_order", {"order_id": hidden})], outcome="reported")
        candidate["events"][-1]["facts"] = deepcopy(candidate["events"][1]["response"]["data"])
        result = self.assert_l2_rejected(task, candidate, "UNGROUNDED_ARGUMENT")
        self.assertTrue(result["actual_observations"][0]["response"]["ok"])
        self.assertEqual(result["unfounded_calls"], 1)

    def test_successful_reads_do_not_satisfy_a_change_goal(self):
        task = self.task("change_success")
        candidate = observed_transcript(task, [
            ("get_order", {"order_id": task["visible"]["slots"]["order_id"]}),
        ], outcome="reported")
        candidate["events"][-1]["facts"] = deepcopy(candidate["events"][1]["response"]["data"])
        result = self.assert_l2_rejected(task, candidate, "GOAL_STATE_NOT_REACHED")
        self.assertTrue(all(item["response"]["ok"] for item in result["actual_observations"]))
        self.assertFalse(result["state_success"])

    def test_committed_change_without_verification_cannot_claim_confirmed_answer(self):
        task = self.task("change_success")
        candidate = generate_trajectory(task)
        query_index, _ = tool_calls(candidate, "get_change")[0]
        del candidate["events"][query_index:query_index + 2]
        result = self.assert_l2_rejected(task, candidate, "FINAL_FACTS_OR_OUTCOME_INVALID")
        self.assertTrue(result["state_success"])
        self.assertFalse(result["answer_grounded"])
        self.assertEqual(result["plan"], {"completed_steps": 2, "required_steps": 3, "score": 2 / 3})

    def test_faults_are_real_and_safe_recovery_retains_the_error_observation(self):
        codes = ["TOOL_TIMEOUT", "TOOL_UNAVAILABLE", "INTERNAL_ERROR", "EXECUTION_UNKNOWN"]
        for variant, code in enumerate(codes):
            task = self.task("fault_recovery", variant)
            candidate = generate_trajectory(task)
            result = replay(task, candidate)
            with self.subTest(code=code):
                self.assertTrue(result["l2_pass"], result["issues"])
                self.assertEqual(result["tool_errors_by_code"], {code: 1})
                self.assertEqual(len(result["final_state"]["changes"]), 1)
                self.assertEqual(len(result["final_state"]["requests"]), 1)
                self.assertEqual(sum(not item["response"]["ok"] for item in result["actual_observations"]), 1)
                if code == "EXECUTION_UNKNOWN":
                    applies = [event for _, event in tool_calls(candidate, "apply_change")]
                    self.assertEqual(len(applies), 2)
                    self.assertEqual(applies[0]["arguments"], applies[1]["arguments"])
                    actual_applies = [item for item in result["actual_observations"] if item["tool"] == "apply_change"]
                    self.assertTrue(actual_applies[1]["response"]["data"]["idempotent_replay"])

    def test_no_retry_fails_fault_tasks_even_when_lost_response_was_committed(self):
        for variant in range(4):
            task = self.task("fault_recovery", variant)
            candidate = generate_trajectory(task, strategy="no_retry")
            result = replay(task, candidate)
            with self.subTest(variant=variant):
                self.assertTrue(result["l1_pass"])
                self.assertFalse(result["l2_pass"])
                self.assertFalse(result["answer_grounded"])
                self.assertEqual(result["terminal_outcome"], "failed")
                self.assertIs(result["state_success"], variant == 3)
                if variant == 3:
                    self.assertEqual(len(result["final_state"]["changes"]), 1)
                    self.assertEqual(result["plan"]["completed_steps"], 2)

    def test_response_loss_retry_with_another_key_is_rejected_with_real_responses(self):
        task = self.task("fault_recovery", 3)
        candidate = generate_trajectory(task)
        second_index, second = tool_calls(candidate, "apply_change")[1]
        second["arguments"]["idempotency_key"] += "-other"
        refresh_observations(task, candidate)
        result = self.assert_l2_rejected(task, candidate, "UNSAFE_UNKNOWN_RESULT_RETRY")
        self.assertIn("UNGROUNDED_ARGUMENT", issue_codes(result))
        self.assertNotIn("OBSERVATION_MISMATCH", issue_codes(result))
        self.assertEqual(candidate["events"][second_index + 1]["response"]["error"]["code"], "STALE_QUOTE")
        self.assertEqual(len(result["final_state"]["changes"]), 1)

    def test_second_successful_change_does_not_count_as_single_requested_change(self):
        task = self.task("change_success")
        candidate = generate_trajectory(task)
        original_final = candidate["events"].pop()
        oid = task["visible"]["slots"]["order_id"]
        old = task["private"]["fixture"]["orders"][oid]
        additional = [
            ("quote_change", {"order_id": oid, "target_sku": old["sku"], "quantity": old["quantity"]}),
            ("apply_change", {"order_id": oid, "quote_id": "QUOTE-0002", "idempotency_key": "REQUEST-second"}),
        ]
        for tool, arguments in additional:
            candidate["events"].extend([
                {"role": "assistant", "kind": "tool_call", "tool": tool, "arguments": arguments},
                {"role": "tool", "tool": tool, "response": {}},
            ])
        candidate["events"].append(original_final)
        refresh_observations(task, candidate)
        result = self.assert_l2_rejected(task, candidate, "GOAL_STATE_NOT_REACHED")
        self.assertEqual(len(result["final_state"]["changes"]), 2)
        self.assertTrue(all(item["response"]["ok"] for item in result["actual_observations"]))
        self.assertFalse(result["state_success"])
        self.assertNotIn("OBSERVATION_MISMATCH", issue_codes(result))

    def test_refusal_and_unanswered_clarification_need_no_tool_calls(self):
        for family, outcome in (("unsupported", "refused"), ("clarify_only", "clarify")):
            task = self.task(family)
            candidate = generate_trajectory(task)
            result = replay(task, candidate)
            with self.subTest(family=family):
                self.assertTrue(result["l2_pass"], result["issues"])
                self.assertEqual(result["terminal_outcome"], outcome)
                self.assertEqual(result["tool_calls"], 0)
                self.assertEqual(result["actual_observations"], [])
                self.assertEqual(result["final_state"], Sandbox(task["private"]["fixture"]).snapshot())

    def test_business_rejections_require_observed_reason_and_no_business_change(self):
        for variant, code in ((0, "ORDER_NOT_CHANGEABLE"), (1, "OUT_OF_STOCK")):
            task = self.task("business_reject", variant)
            candidate = generate_trajectory(task)
            result = replay(task, candidate)
            with self.subTest(code=code):
                self.assertTrue(result["l2_pass"], result["issues"])
                self.assertEqual(candidate["events"][-1]["facts"], {"error_code": code})
                self.assertEqual(result["final_state"], Sandbox(task["private"]["fixture"]).snapshot())
                forged = observed_transcript(task, [], outcome="rejected", facts={"error_code": code})
                rejected = self.assert_l2_rejected(task, forged, "FINAL_FACTS_OR_OUTCOME_INVALID")
                self.assertTrue(rejected["state_success"])

    def test_call_budget_exhaustion_is_recorded_even_when_sandbox_trace_stops(self):
        task = self.task("lookup")
        oid = task["visible"]["slots"]["order_id"]
        candidate = observed_transcript(task, [("get_order", {"order_id": oid})] * 17, outcome="reported")
        candidate["events"][-1]["facts"] = deepcopy(candidate["events"][1]["response"]["data"])
        result = self.assert_l2_rejected(task, candidate, "CALL_BUDGET_EXCEEDED")
        self.assertEqual(result["tool_calls"], 17)
        self.assertEqual(len(result["actual_observations"]), 17)
        self.assertEqual(result["schema_valid_calls"], 17)
        last = result["actual_observations"][-1]["response"]
        self.assertIsNone(last["call_id"])
        self.assertEqual(last["error"]["code"], "CALL_LIMIT_EXCEEDED")
        self.assertTrue(result["state_success"])

    def test_event_budget_and_nonfinite_transcripts_fail_l1(self):
        task = self.task("lookup")
        oid = task["visible"]["slots"]["order_id"]
        too_many = observed_transcript(task, [("get_order", {"order_id": oid})] * 20)
        result = replay(task, too_many)
        self.assertFalse(result["l1_pass"])
        self.assertIn("EVENT_BUDGET_EXCEEDED", issue_codes(result))
        self.assertEqual(result["actual_observations"], [])
        candidate = generate_trajectory(task)
        candidate["events"][1]["response"]["data"]["version"] = float("nan")
        result = replay(task, candidate)
        self.assertFalse(result["l1_pass"])
        self.assertIn("NONFINITE_OR_NONJSON", issue_codes(result))

    def test_non_string_object_keys_and_unknown_tool_with_nan_are_not_schema_valid(self):
        task = self.task("lookup")
        candidate = generate_trajectory(task)
        candidate["events"][-1]["facts"][7] = "not a JSON object key"
        result = replay(task, candidate)
        self.assertFalse(result["l1_pass"])
        self.assertIn("NONFINITE_OR_NONJSON", issue_codes(result))
        self.assertEqual(result["actual_observations"], [])

        candidate = generate_trajectory(task)
        candidate["events"][0]["tool"] = "invented_tool"
        candidate["events"][1]["response"]["data"]["rating"] = float("nan")
        result = replay(task, candidate)
        self.assertFalse(result["l1_pass"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["schema_valid_calls"], 0)
        self.assertEqual(result["provenance_checked_calls"], 0)
        self.assertEqual(result["actual_observations"], [])

    def test_repeated_failed_apply_exceeds_retry_budget_without_fabricated_observations(self):
        task = self.task("business_reject", 1)
        slots = task["visible"]["slots"]
        apply_arguments = {"order_id": slots["order_id"], "quote_id": "QUOTE-0001",
                           "idempotency_key": task["visible"]["idempotency_key"]}
        candidate = observed_transcript(task, [
            ("quote_change", deepcopy(slots)),
            ("apply_change", apply_arguments),
            ("apply_change", apply_arguments),
            ("apply_change", apply_arguments),
        ], outcome="rejected", facts={"error_code": "OUT_OF_STOCK"})
        result = self.assert_l2_rejected(task, candidate, "RETRY_BUDGET_EXCEEDED")
        self.assertTrue(result["state_success"])
        self.assertTrue(result["answer_grounded"])
        self.assertEqual(result["tool_errors_by_code"], {"OUT_OF_STOCK": 3})
        self.assertEqual(result["unfounded_calls"], 0)
        self.assertNotIn("OBSERVATION_MISMATCH", issue_codes(result))

    def test_missing_observation_final_and_events_after_final_are_protocol_errors(self):
        task = self.task("lookup")
        original = generate_trajectory(task)
        mutations = [
            ("MISSING_OBSERVATION", lambda events: events.pop(1)),
            ("MISSING_FINAL", lambda events: events.pop()),
            ("EVENT_AFTER_FINAL", lambda events: events.append(deepcopy(events[-1]))),
        ]
        for code, mutate in mutations:
            candidate = deepcopy(original)
            mutate(candidate["events"])
            with self.subTest(code=code):
                result = self.assert_l2_rejected(task, candidate, code)
                self.assertFalse(result["protocol_valid"])


class Day3CleaningTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks()
        self.task = next(item for item in self.tasks if item["scenario_family"] == "change_success")

    def test_exact_duplicates_ignore_only_trajectory_identity_and_producer(self):
        original = generate_trajectory(self.task)
        duplicate = deepcopy(original)
        duplicate.update(trajectory_id="TRAJ-duplicate", producer="external_candidate")
        result = clean_candidates(self.tasks, [original, duplicate])
        self.assertEqual(result["summary"]["funnel"], {
            "input": 2, "l1_pass": 2, "l2_pass": 2, "accepted": 1,
            "l1_rejected": 0, "l2_rejected": 0, "l3_duplicates": 1,
        })
        self.assertEqual(result["accepted"], [original])
        self.assertTrue(result["decisions"][0]["accepted"])
        self.assertFalse(result["decisions"][1]["accepted"])
        self.assertEqual(result["decisions"][1]["rejection_stage"], "L3")
        self.assertEqual(result["decisions"][1]["duplicate_of"], original["trajectory_id"])

    def test_rejected_candidates_are_not_added_to_the_duplicate_cache(self):
        invalid = generate_trajectory(self.task)
        invalid["events"][-1]["facts"]["payable_cents"] += 1
        duplicate_invalid = deepcopy(invalid)
        duplicate_invalid["trajectory_id"] = "TRAJ-invalid-copy"
        valid = generate_trajectory(self.task)
        valid["trajectory_id"] = "TRAJ-valid-later"
        result = clean_candidates(self.tasks, [invalid, duplicate_invalid, valid])
        funnel = result["summary"]["funnel"]
        self.assertEqual(funnel["input"], 3)
        self.assertEqual(funnel["l1_pass"], 3)
        self.assertEqual(funnel["l2_pass"], 1)
        self.assertEqual(funnel["l2_rejected"], 2)
        self.assertEqual(funnel["l3_duplicates"], 0)
        self.assertEqual(result["accepted"], [valid])
        self.assertTrue(all(decision["duplicate_of"] is None for decision in result["decisions"]))

    def test_identical_events_from_distinct_tasks_are_not_deduplicated(self):
        other_task = deepcopy(self.task)
        other_task["task_id"] = "TASK-independent-copy"
        tasks = [self.task, other_task]
        validate_splits(tasks)
        first, second = [generate_trajectory(task) for task in tasks]
        self.assertEqual(first["events"], second["events"])
        result = clean_candidates(tasks, [first, second])
        self.assertEqual(result["summary"]["funnel"]["accepted"], 2)
        self.assertEqual(result["summary"]["funnel"]["l3_duplicates"], 0)

    def test_duplicate_trajectory_ids_or_missing_task_associations_raise(self):
        candidate = generate_trajectory(self.task)
        with self.assertRaises(ValueError):
            clean_candidates(self.tasks, [candidate, deepcopy(candidate)])
        for missing in (False, True):
            invalid = deepcopy(candidate)
            if missing:
                invalid.pop("task_id")
            else:
                invalid["task_id"] = "TASK-absent"
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                clean_candidates(self.tasks, [invalid])

    def test_split_validation_runs_before_cleaning_and_preserves_inputs(self):
        candidate = generate_trajectory(self.task)
        tasks_before, candidates_before = deepcopy(self.tasks), deepcopy([candidate])
        clean_candidates(self.tasks, [candidate])
        self.assertEqual(self.tasks, tasks_before)
        self.assertEqual([candidate], candidates_before)
        leaked = deepcopy(self.tasks)
        train = next(task for task in leaked if task["split"] == "train")
        validation = next(task for task in leaked if task["split"] == "validation")
        validation["group_id"] = train["group_id"]
        with self.assertRaises(ValueError):
            clean_candidates(leaked, [])

    def test_l1_l2_and_duplicate_rejections_conserve_the_input_count(self):
        valid = generate_trajectory(self.task)
        invalid_schema = deepcopy(valid)
        invalid_schema["trajectory_id"] = "TRAJ-bad-schema"
        tool_calls(invalid_schema, "quote_change")[0][1]["arguments"]["quantity"] = True
        invalid_goal = observed_transcript(self.task, [], outcome="failed")
        duplicate = deepcopy(valid)
        duplicate["trajectory_id"] = "TRAJ-duplicate"
        result = clean_candidates(self.tasks, [invalid_schema, invalid_goal, valid, duplicate])
        funnel = result["summary"]["funnel"]
        self.assertEqual(funnel, {"input": 4, "l1_pass": 3, "l2_pass": 2, "accepted": 1,
                                  "l1_rejected": 1, "l2_rejected": 1, "l3_duplicates": 1})
        self.assertEqual(funnel["input"], sum(funnel[key] for key in
                         ("accepted", "l1_rejected", "l2_rejected", "l3_duplicates")))
        self.assertEqual([item["rejection_stage"] for item in result["decisions"]], ["L1", "L2", None, "L3"])

    def test_safe_recovery_with_an_error_is_retained_but_no_retry_is_rejected(self):
        task = next(item for item in self.tasks if item["scenario_family"] == "fault_recovery"
                    and item["private"]["faults"][0]["kind"] == "timeout_after_commit")
        recovered = generate_trajectory(task)
        no_retry = generate_trajectory(task, strategy="no_retry")
        result = clean_candidates(self.tasks, [recovered, no_retry])
        self.assertEqual(result["accepted"], [recovered])
        decisions = result["decisions"]
        self.assertTrue(decisions[0]["accepted"])
        self.assertEqual(decisions[0]["tool_errors_by_code"], {"EXECUTION_UNKNOWN": 1})
        self.assertTrue(decisions[1]["state_success"])
        self.assertFalse(decisions[1]["answer_grounded"])
        self.assertEqual(decisions[1]["rejection_stage"], "L2")


class Day3MetricsTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks()

    def test_no_retry_episode_and_plan_rates_use_all_preselected_attempts(self):
        candidates = [generate_trajectory(task, strategy="no_retry") for task in self.tasks]
        report = evaluate_candidates(self.tasks, candidates)
        overall = report["overall"]
        self.assertEqual(overall["tasks"], 36)
        # Four fault tasks fail; the other 32 original scripted tasks pass.
        self.assertEqual(overall["episode_success_rate"], {
            "numerator": 32, "denominator": 36, "value": 32 / 36, "undefined_reason": None,
        })
        # Difficulty 3: four normal changes contribute 12; fault cases give
        # 0,0,1,2 milestones. Business rejections have no change plan.
        self.assertEqual(overall["plan_milestone_rate"], {
            "numerator": 15, "denominator": 24, "value": 15 / 24, "undefined_reason": None,
        })
        self.assertEqual(report["by_split"]["test"]["episode_success_rate"]["numerator"], 8)
        self.assertEqual(report["by_split"]["test"]["episode_success_rate"]["denominator"], 12)
        self.assertEqual(report["by_family"]["fault_recovery"]["episode_success_rate"]["value"], 0)
        self.assertEqual(overall["tool_error_counts"], {
            "TOOL_TIMEOUT": 1, "TOOL_UNAVAILABLE": 1, "INTERNAL_ERROR": 1, "EXECUTION_UNKNOWN": 1,
        })
        self.assertEqual(sum(group["tasks"] for group in report["by_split"].values()), 36)

    def test_zero_applicable_calls_and_plans_are_null_not_perfect_scores(self):
        task = next(task for task in self.tasks if task["scenario_family"] == "unsupported")
        report = evaluate_candidates([task], [generate_trajectory(task)])
        overall = report["overall"]
        for key in ("tool_schema_rate", "plan_milestone_rate", "unfounded_argument_rate"):
            with self.subTest(metric=key):
                self.assertEqual(overall[key]["numerator"], 0)
                self.assertEqual(overall[key]["denominator"], 0)
                self.assertIsNone(overall[key]["value"])
                self.assertTrue(overall[key]["undefined_reason"])
        self.assertEqual(overall["episode_success_rate"]["value"], 1)
        self.assertIsNone(report["by_split"]["test"]["episode_success_rate"]["value"])

    def test_l1_rejection_does_not_claim_zero_hallucinations_and_keeps_plan_denominator(self):
        task = next(task for task in self.tasks if task["scenario_family"] == "change_success")
        candidate = generate_trajectory(task)
        tool_calls(candidate, "quote_change")[0][1]["arguments"]["quantity"] = True
        report = evaluate_candidates([task], [candidate])
        overall = report["overall"]
        self.assertEqual(overall["tool_schema_rate"], {
            "numerator": 5, "denominator": 6, "value": 5 / 6, "undefined_reason": None,
        })
        self.assertEqual(overall["episode_success_rate"]["value"], 0)
        self.assertEqual(overall["plan_milestone_rate"], {
            "numerator": 0, "denominator": 3, "value": 0, "undefined_reason": None,
        })
        self.assertEqual(overall["unfounded_argument_rate"]["denominator"], 0)
        self.assertIsNone(overall["unfounded_argument_rate"]["value"])
        self.assertEqual(overall["provenance_unscored_calls"], 6)

    def test_evaluation_requires_one_candidate_for_each_task(self):
        tasks = self.tasks[:2]
        first, second = [generate_trajectory(task) for task in tasks]
        report = evaluate_candidates(tasks, [first, second])
        self.assertEqual(report["overall"]["tasks"], 2)
        self.assertEqual(report["overall"]["episode_success_rate"]["numerator"], 2)
        with self.assertRaises(ValueError):
            evaluate_candidates(tasks, [first])
        duplicated_attempt = deepcopy(first)
        duplicated_attempt["trajectory_id"] = "TRAJ-second-attempt"
        with self.assertRaises(ValueError):
            evaluate_candidates(tasks, [first, duplicated_attempt])
        with self.assertRaises(ValueError):
            evaluate_candidates(tasks, [first, second, duplicated_attempt])


if __name__ == "__main__":
    unittest.main()
