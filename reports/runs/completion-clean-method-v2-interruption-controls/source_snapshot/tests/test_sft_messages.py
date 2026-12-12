"""Message-boundary and split evidence tests; no tokenizer or model is used."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentposttrain import Sandbox
from agentposttrain.scripted import generate_trajectory
from agentposttrain.sft_messages import (
    SYSTEM_PROMPT, build_conversations, canonical_json, preference_audit,
)
from agentposttrain.tasks import digest, generate_tasks, public_view


class SFTMessageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate_tasks()
        cls.references = [generate_trajectory(task) for task in cls.tasks]
        cls.no_retry = [generate_trajectory(task, "no_retry") for task in cls.tasks]

    def example(self, family):
        index = next(i for i, task in enumerate(self.tasks) if task["scenario_family"] == family)
        return deepcopy(self.tasks[index]), deepcopy(self.references[index])

    def test_lookup_has_hand_checked_message_order_and_actual_response(self):
        task, candidate = self.example("lookup")
        record = build_conversations(self.tasks, [candidate])[0]
        messages = record["messages"]
        self.assertEqual([message["role"] for message in messages],
                         ["system", "user", "assistant", "tool", "assistant"])
        self.assertEqual(messages[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertEqual(json.loads(messages[1]["content"]), task["visible"])
        arguments = {"order_id": task["visible"]["slots"]["order_id"]}
        self.assertEqual(messages[2], {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_order", "arguments": arguments}}]})
        actual = Sandbox(task["private"]["fixture"]).call("get_order", arguments)
        self.assertEqual(messages[3], {"role": "tool", "name": "get_order",
                                      "content": canonical_json(actual)})
        self.assertEqual(json.loads(messages[-1]["content"]), {
            "kind": "final", "outcome": "reported", "text": "已查询当前订单。", "facts": actual["data"]})

    def test_missing_order_reply_is_not_visible_before_actual_user_event(self):
        task, candidate = self.example("missing_order")
        messages = build_conversations(self.tasks, [candidate])[0]["messages"]
        missing_id = task["private"]["user_replies"][0]["slots"]["order_id"]
        self.assertEqual([row["role"] for row in messages[:6]],
                         ["system", "user", "assistant", "user", "assistant", "tool"])
        self.assertNotIn(missing_id, canonical_json(messages[:3]))
        clarification = json.loads(messages[2]["content"])
        self.assertEqual(clarification["kind"], "clarify")
        self.assertEqual(clarification["requested_slots"], ["order_id"])
        self.assertEqual(json.loads(messages[3]["content"]), {
            "text": task["private"]["user_replies"][0]["text"], "slots": {"order_id": missing_id}})
        self.assertEqual(messages[4]["tool_calls"][0]["function"]["arguments"], {"order_id": missing_id})

    def test_unanswered_clarification_does_not_invent_user_reply(self):
        _, candidate = self.example("clarify_only")
        messages = build_conversations(self.tasks, [candidate])[0]["messages"]
        self.assertEqual([row["role"] for row in messages], ["system", "user", "assistant", "assistant"])
        self.assertEqual(json.loads(messages[2]["content"])["kind"], "clarify")
        self.assertEqual(json.loads(messages[3]["content"])["outcome"], "clarify")

    def test_metadata_private_values_and_future_slots_do_not_enter_initial_prompt(self):
        task, candidate = self.example("missing_order")
        record = build_conversations(self.tasks, [candidate])[0]
        self.assertEqual(set(record), {"schema_version", "task_id", "trajectory_id", "split", "group_id",
                                       "scenario_family", "source_hashes", "tools", "messages"})
        initial = json.loads(record["messages"][1]["content"])
        self.assertEqual(set(initial), {"instruction", "intent", "slots", "idempotency_key"})
        self.assertNotIn("order_id", initial["slots"])
        self.assertEqual(record["tools"], public_view(task)["tools"])
        self.assertEqual(record["source_hashes"], {
            "task_sha256": digest(task), "trajectory_sha256": digest(candidate),
            "public_input_sha256": digest(public_view(task)), "fixture_sha256": digest(task["private"]["fixture"])})
        message_text = canonical_json(record["messages"])
        for value in (task["task_id"], task["group_id"], task["template_id"], task["scenario_family"]):
            self.assertNotIn(value, message_text)
        untouched = next(oid for oid in task["private"]["fixture"]["orders"] if oid != task["private"]["goal"]["order_id"])
        self.assertNotIn(untouched, message_text)

    def test_events_and_metadata_are_owned_and_inputs_are_unchanged(self):
        tasks, candidates = deepcopy(self.tasks), deepcopy(self.references)
        before = digest([tasks, candidates])
        records = build_conversations(tasks, candidates)
        self.assertEqual(digest([tasks, candidates]), before)
        pristine_second_tools = deepcopy(records[1]["tools"])
        records[0]["tools"].clear()
        records[0]["messages"][2]["tool_calls"][0]["function"]["arguments"].clear()
        records[0]["source_hashes"].clear()
        self.assertEqual(records[1]["tools"], pristine_second_tools)
        self.assertEqual(digest([tasks, candidates]), before)

    def test_empty_accepted_subset_stays_empty(self):
        self.assertEqual(build_conversations(self.tasks, []), [])

    def test_protocol_markers_are_preserved_for_encoder_rejection_not_cleaned(self):
        # This layer does not render a chat template. The encoder must recursively
        # reject these strings; silently replacing them changes the source evidence.
        task, _ = self.example("missing_order")
        marker = "<|im_start|><|im_end|><|endoftext|><tool_call><tool_response>"
        task["visible"]["instruction"] += marker
        task["private"]["user_replies"][0]["text"] += marker
        candidate = generate_trajectory(task)
        candidate["events"][-1]["text"] += marker
        messages = build_conversations([task], [candidate])[0]["messages"]
        self.assertTrue(json.loads(messages[1]["content"])["instruction"].endswith(marker))
        self.assertTrue(json.loads(messages[3]["content"])["text"].endswith(marker))
        self.assertTrue(json.loads(messages[-1]["content"])["text"].endswith(marker))

    def test_forged_response_final_hash_or_facts_are_rejected(self):
        for mutation in ("observation", "hash", "facts"):
            task, candidate = self.example("lookup")
            if mutation == "observation": candidate["events"][1]["response"]["data"]["quantity"] += 1
            elif mutation == "hash": candidate["final_state_sha256"] = "0" * 64
            else: candidate["events"][-1]["facts"]["quantity"] += 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                build_conversations([task], [candidate])

    def test_negative_control_is_rejected_even_if_exact_copy_passes_replay(self):
        task, candidate = self.example("lookup")
        candidate["producer"] = "negative_control"
        with self.assertRaises(ValueError): build_conversations([task], [candidate])

    def test_unknown_task_duplicate_trajectory_and_duplicate_attempt_are_rejected(self):
        for mode in ("unknown", "duplicate_id", "duplicate_attempt"):
            first, second = deepcopy(self.references[:2])
            if mode == "unknown": first["task_id"] = "TASK-unknown"
            elif mode == "duplicate_id": second["trajectory_id"] = first["trajectory_id"]
            else:
                second = deepcopy(first)
                second["trajectory_id"] += "-another"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                build_conversations(self.tasks, [first, second])

    def test_whole_task_manifest_is_checked_even_for_train_subset(self):
        tasks = deepcopy(self.tasks)
        validation = next(task for task in tasks if task["split"] == "validation")
        validation["group_id"] = tasks[0]["group_id"]
        with self.assertRaises(ValueError): build_conversations(tasks, [self.references[0]])
        with self.assertRaises(ValueError): build_conversations(self.tasks + [self.tasks[0]], [])

    def test_identical_visible_and_fixture_across_splits_is_rejected(self):
        first, _ = self.example("lookup")
        second = deepcopy(first)
        second.update(task_id="TASK-clone", group_id="GROUP-clone", template_id="TEMPLATE-clone",
                      scenario_family="unsupported", split="validation")
        with self.assertRaises(ValueError): build_conversations([first, second], [])

    def test_failed_no_retry_is_not_a_successful_sft_demonstration(self):
        failed = next(candidate for candidate in self.no_retry if candidate["events"][-1]["outcome"] == "failed")
        with self.assertRaises(ValueError): build_conversations(self.tasks, [failed])

    def test_default_preference_audit_keeps_four_test_differences_out_of_training(self):
        before = digest([self.tasks, self.references, self.no_retry])
        result = preference_audit(self.tasks, self.references, self.no_retry)
        self.assertEqual(result["summary"]["task_count"], 36)
        self.assertEqual(result["summary"]["eligible_training_pairs"], 0)
        self.assertEqual(result["summary"]["reason_counts"], {"heldout_not_training": 4, "tie_success": 32})
        differences = [row for row in result["decisions"] if row["reason"] == "heldout_not_training"]
        self.assertEqual(len(differences), 4)
        self.assertTrue(all(row["split"] == "test" and not row["eligible"] for row in differences))
        self.assertTrue(all(row["chosen_l2_success"] and not row["rejected_l2_success"] for row in differences))
        self.assertEqual(digest([self.tasks, self.references, self.no_retry]), before)

    def test_pairing_is_by_task_not_positional_order_and_hashes_bind_inputs(self):
        result = preference_audit(self.tasks, list(reversed(self.references)), self.no_retry)
        first = result["decisions"][0]
        self.assertEqual(first["task_id"], self.tasks[0]["task_id"])
        self.assertEqual(first["chosen_trajectory_id"], self.references[0]["trajectory_id"])
        self.assertEqual(first["fixture_sha256"], digest(self.tasks[0]["private"]["fixture"]))
        self.assertEqual(first["public_input_sha256"], digest(public_view(self.tasks[0])))

    def test_preference_requires_one_candidate_per_task_and_distinct_ids(self):
        for chosen, rejected in ((self.references[:-1], self.no_retry),
                                 (self.references, self.no_retry + [self.no_retry[0]])):
            with self.assertRaises(ValueError): preference_audit(self.tasks, chosen, rejected)
        rejected = deepcopy(self.no_retry)
        rejected[0]["trajectory_id"] = self.references[0]["trajectory_id"]
        with self.assertRaises(ValueError): preference_audit(self.tasks, self.references, rejected)

    def test_preference_rejects_negative_controls_and_fake_failure_evidence(self):
        for mode in ("control", "observation", "hash", "fake_final"):
            rejected = deepcopy(self.no_retry)
            if mode == "control": rejected[0]["producer"] = "negative_control"
            elif mode == "observation": rejected[0]["events"][1]["response"]["call_id"] = "CALL-fake"
            elif mode == "hash": rejected[0]["final_state_sha256"] = "0" * 64
            else:
                rejected[0]["events"][-1].update(outcome="failed", facts={"error_code": "TOOL_TIMEOUT"})
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                preference_audit(self.tasks, self.references, rejected)

    def test_train_strict_success_can_be_eligible_without_reassigning_test_tasks(self):
        # An isolated unit fixture verifies the eligibility branch. This is not a
        # new exported Day 3 failure strategy or a claim that default train has pairs.
        task, _ = self.example("change_success")
        task["private"]["faults"] = [{"tool": "get_order", "kind": "timeout_before", "times": 1}]
        reference = generate_trajectory(task)
        no_retry = generate_trajectory(task, "no_retry")
        result = preference_audit([task], [reference], [no_retry])
        self.assertEqual(result["summary"]["eligible_training_pairs"], 1)
        self.assertEqual(result["decisions"][0]["reason"], "train_strict_success_over_failure")
        self.assertEqual(result["decisions"][0]["split"], "train")

    def test_invalid_containers_fail_without_partial_output(self):
        for tasks, candidates in (([], []), (tuple(self.tasks), []), (self.tasks, None),
                                  (self.tasks, [{"trajectory_id": "incomplete"}])):
            with self.subTest(tasks_type=type(tasks), candidates_type=type(candidates)), self.assertRaises(ValueError):
                build_conversations(tasks, candidates)


if __name__ == "__main__":
    unittest.main()
