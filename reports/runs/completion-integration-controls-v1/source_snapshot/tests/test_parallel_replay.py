"""Audit real archived scripted-control records; no new pool/model is run."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
sys.path.insert(0, str(AGENT / "src"))
from agentposttrain import parallel_replay as replay


def source_task(split="train"):
    oid = "CONTROL-" + split.upper(); sku = "HAND-" + split.upper()
    return {"task_id": "control-" + split, "family": "order", "split": split,
            "visible": {"instruction": "original synthetic read-only exercise", "slots": {"order_id": oid}},
            "private": {"fixture": {"schema_version": 1, "data_origin": "synthetic",
                        "catalog": {sku: {"unit_price_cents": 700}}, "inventory": {sku: 12},
                        "orders": {oid: {"order_id": oid, "sku": sku, "quantity": 3, "status": "paid", "version": 1}}},
                        "goal": {"not_used_by_judge": True}}}


def archived(split="train"):
    p = HERE / "fixtures/parallel_scripted_control" / (split + ".json")
    return json.loads(p.read_text(encoding="utf-8"))


class FakeTokenizer:
    """Explicit token-contract oracle, no learned tokenizer or model."""
    eos_token_id = 151645

    def __init__(self, raw_texts):
        self.texts = raw_texts

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return self.texts[ids[0] - 17] + (replay.EOS_TEXT if ids[-1] == self.eos_token_id else "")

    def apply_chat_template(self, messages, **kwargs):
        return [41, 42] if len(messages) == 2 else [41, 42, 43, 44]


def with_token_contract(record):
    r = deepcopy(record)
    texts = []
    for i, call in enumerate(r["model_calls"]):
        raw = call["raw_engine_response"][0]; texts.append(raw["text"])
        raw.update(output_ids=[17 + i, 151645], output_tokens=2,
                   input_tokens=2 if i == 0 else 4, raw_generated_text=raw["text"] + replay.EOS_TEXT,
                   temperature=0.)
        prompt_ids = [41, 42] if i == 0 else [41, 42, 43, 44]
        raw["server_response"] = {"output_ids": raw["output_ids"][:], "output_tokens": 2,
                                 "input_tokens": len(prompt_ids), "finish_reason": "stop",
                                 "raw_text": raw["raw_generated_text"], "temperature": 0., "max_new_tokens": 256,
                                 "prompt_ids_sha256": replay.digest(prompt_ids)}
    return r, FakeTokenizer(texts)


class ReplayTests(unittest.TestCase):
    def assert_rejected(self, record, task=None, code=None, **kwargs):
        result = replay.replay_parallel(task or source_task(), record, **kwargs)
        self.assertFalse(result["success"], result)
        self.assertFalse(result["consistent"])
        self.assertIsNone(result["messages"])
        self.assertEqual(result["assistant_targets"], [])
        if code:
            self.assertIn(code, result["reason_codes"])
        return result

    def test_real_archived_controls_replay_and_hand_calculated_payment(self):
        for split in ("train", "validation"):
            t = source_task(split); r = archived(split); before = deepcopy((t, r))
            result = replay.replay_parallel(t, r, expected_record_sha256=replay.digest(r))
            self.assertTrue(result["success"], result)
            self.assertEqual(result["serial_replay_calls"], 3)
            self.assertFalse(result["concurrency_reexecuted"])
            self.assertFalse(result["token_evidence_present"])
            self.assertTrue(result["record_anchor_checked"])
            self.assertTrue(result["l1_pass"])
            self.assertTrue(result["l2_pass"])
            self.assertFalse(result["eligible_for_sft"])
            self.assertEqual(result["assistant_targets"], [])
            self.assertEqual(result["facts"]["captured_cents"], 3 * 700)
            self.assertEqual(result["facts"]["balance_cents"], 2100)
            self.assertEqual(result["facts"]["refunded_cents"], 0)
            self.assertEqual(result["facts"]["shipping_status"], "not_shipped")
            self.assertEqual((t, r), before)
            self.assertEqual(result["messages"][:-1], r["model_calls"][1]["messages"])

    def test_forced_serial_audit_does_not_start_a_process_or_import_producer(self):
        import multiprocessing
        import concurrent.futures
        with patch.object(multiprocessing, "get_context", side_effect=AssertionError("no pool")), \
             patch.object(concurrent.futures, "ProcessPoolExecutor", side_effect=AssertionError("no pool")):
            result = replay.replay_parallel(source_task(), archived())
        self.assertTrue(result["success"])
        self.assertNotIn("parallel_read_control", sys.modules)

    def test_raw_first_response_whitespace_kept_as_its_own_target(self):
        r = archived(); raw = r["model_calls"][0]["raw_engine_response"][0]
        raw["text"] = json.dumps(json.loads(raw["text"]), indent=2)
        r, tokenizer = with_token_contract(r)
        result = replay.replay_parallel(source_task(), r, tokenizer=tokenizer,
                    expected_record_sha256=replay.digest(r), model_provenance_verified=True)
        self.assertTrue(result["success"], result)
        self.assertTrue(result["canonicalized_first_assistant"])
        self.assertEqual(result["assistant_targets"][0]["raw_response"], raw["text"])
        self.assertNotEqual(result["messages"][2]["content"], raw["text"])
        for i, target in enumerate(result["assistant_targets"]):
            self.assertEqual(target["messages"], r["model_calls"][i]["messages"])
            self.assertEqual(target["raw_response"], r["model_calls"][i]["raw_engine_response"][0]["text"])
            self.assertTrue(target["supervise_last_only"])

    def test_forged_observation_rejected_even_if_embedded_prompt_is_updated(self):
        r = archived(); row = r["batch"]["results"][0]
        row["response"]["data"]["quantity"] = 4
        row["trace"][0]["result"]["data"]["quantity"] = 4
        message = r["model_calls"][1]["messages"][-1]
        obj = json.loads(message["content"]); obj["observations"][0]["response"]["data"]["quantity"] = 4
        message["content"] = json.dumps(obj, ensure_ascii=False)
        r["model_calls"][1]["messages_sha256"] = replay.digest(r["model_calls"][1]["messages"])
        result = self.assert_rejected(r, code="FORGED_OBSERVATION")
        self.assertEqual(result["serial_replay_calls"], 1)
        self.assertTrue(result["l1_pass"])
        self.assertFalse(result["l2_pass"])

    def test_malformed_batch_is_rejected_before_any_serial_business_call(self):
        variants = []
        for field, value in (("tool", "apply_cancel"), ("tool", "get_order"), ("arguments", {"order_id": "PRIVATE-OTHER"}),
                             ("arguments", {"order_id": "CONTROL-TRAIN", "extra": 1}), ("arguments", {"order_id": True})):
            r = archived(); action = json.loads(r["model_calls"][0]["raw_engine_response"][0]["text"])
            action["calls"][2][field] = value
            r["model_calls"][0]["raw_engine_response"][0]["text"] = json.dumps(action)
            variants.append(r)
        with patch.object(replay, "CommerceSandbox", side_effect=AssertionError("no partial execution")):
            for r in variants:
                self.assertEqual(self.assert_rejected(r)["serial_replay_calls"], 0)

    def test_raw_protocol_invalids_length_and_duplicate_keys(self):
        for phase in (0, 1):
            for bad in ('```json\n{}\n```', '{"kind":"final","kind":"parallel"}', '{"x":NaN}', '[]', '{} trailing', '\ud800'):
                r = archived(); r["model_calls"][phase]["raw_engine_response"][0]["text"] = bad
                self.assert_rejected(r)
            r = archived(); r["model_calls"][phase]["raw_engine_response"][0]["finish_reason"] = "length"
            self.assert_rejected(r, code="MODEL_NOT_STOPPED")

    def test_wrong_raw_and_record_final_and_boolean_number_are_rejected(self):
        for value in (1, True, "0", None):
            r = archived(); final = r["final"]; final["facts"]["refunded_cents"] = value
            r["model_calls"][1]["raw_engine_response"][0]["text"] = json.dumps(final)
            self.assert_rejected(r, code="UNGROUNDED_FINAL_FACTS")
        r = archived(); r["final"]["facts"]["quantity"] = 99
        self.assert_rejected(r, code="RECORDED_FINAL_MISMATCH")

    def test_forged_input_and_rehashed_input_still_rejected(self):
        for index in (0, 1):
            r = archived(); call = r["model_calls"][index]
            call["messages"][0]["content"] += "PRIVATE-CANARY"
            call["messages_sha256"] = replay.digest(call["messages"])
            self.assert_rejected(r, code="MODEL_INPUT_MISMATCH")

    def test_source_fixture_dependency_state_and_trace_hash_rejections(self):
        mutations = [
            lambda r: r.update(source_task_sha256="0" * 64),
            lambda r: r["batch"].update(fixture_sha256="0" * 64),
            lambda r: r["batch"]["dependency_hashes"].update({"commerce.py": "0" * 64}),
            lambda r: r["batch"].update(initial_state_sha256="0" * 64),
            lambda r: r["batch"]["results"][0].update(state_after_sha256="0" * 64),
            lambda r: r["batch"]["results"][0]["trace"][0].update(call_id="CALL-FAKE"),
        ]
        for mutate in mutations:
            r = archived(); mutate(r); self.assert_rejected(r)
        t = source_task(); t["private"]["fixture"]["inventory"]["HAND-TRAIN"] = 99
        self.assert_rejected(archived(), task=t, code="SOURCE_TASK_HASH")

    def test_forged_pids_interval_barrier_and_overlap_rejected(self):
        mutations = [
            lambda b: b["results"][0].update(pid=42),
            lambda b: b["results"][0].update(pid=True),
            lambda b: b["results"][1].update(pid=b["results"][0]["pid"]),
            lambda b: b["results"][0].update(tool_finished_monotonic_ns=1),
            lambda b: b["results"][0].update(ready_monotonic_ns=b["results"][0]["tool_finished_monotonic_ns"]),
            lambda b: b.update(maximum_actual_tool_call_overlap=99),
            lambda b: b["cleanup"].update(pids_alive_after=[42]),
            lambda b: b["cleanup"].update(owned_pids=[1, 2, 3]),
            lambda b: b.update(reserved_calls=True),
        ]
        for mutate in mutations:
            r = archived(); mutate(r["batch"]); self.assert_rejected(r)

    def test_coherent_pid_rewrite_requires_external_anchor(self):
        original = archived(); r = deepcopy(original)
        mapping = {pid: pid + 100000 for pid in r["batch"]["spawned_pids"]}
        for row in r["batch"]["results"]:
            row["pid"] = mapping[row["pid"]]
        r["batch"]["spawned_pids"] = sorted(mapping.values())
        r["batch"]["cleanup"]["owned_pids"] = [mapping[x] for x in r["batch"]["cleanup"]["owned_pids"]]
        # A self-consistent artifact does not authenticate historical process IDs.
        self.assertTrue(replay.replay_parallel(source_task(), r)["success"])
        self.assert_rejected(r, expected_record_sha256=replay.digest(original), code="RECORD_ANCHOR_MISMATCH")

    def test_token_contract_and_optional_independent_decoder(self):
        r, tokenizer = with_token_contract(archived())
        result = replay.replay_parallel(source_task(), r, tokenizer=tokenizer)
        self.assertTrue(result["success"], result)
        self.assertTrue(result["token_decoding_verified"])
        r["model_calls"][0]["raw_engine_response"][0]["output_ids"][0] = 18
        self.assert_rejected(r, tokenizer=tokenizer)

    def test_sft_export_requires_all_three_external_and_token_gates(self):
        # Explicit synthetic contract fixture; caller True here does not claim
        # these archived scripted examples were produced by a neural model.
        r, tok = with_token_contract(archived())
        options = {"tokenizer": tok, "expected_record_sha256": replay.digest(r), "model_provenance_verified": True}
        passed = replay.replay_parallel(source_task(), r, **options)
        self.assertTrue(passed["eligible_for_sft"])
        self.assertEqual(len(passed["assistant_targets"]), 2)
        for key in options:
            omitted = dict(options); omitted.pop(key)
            result = replay.replay_parallel(source_task(), r, **omitted)
            self.assertTrue(result["success"])
            self.assertFalse(result["eligible_for_sft"])
            self.assertEqual(result["assistant_targets"], [])

    def test_l1_schema_failure_and_l2_source_failure_are_distinct(self):
        r = archived(); raw = r["model_calls"][0]["raw_engine_response"][0]
        action = json.loads(raw["text"]); action["calls"][0]["arguments"]["order_id"] = True
        raw["text"] = json.dumps(action)
        self.assertFalse(self.assert_rejected(r)["l1_pass"])
        action["calls"][0]["arguments"]["order_id"] = "VALID-BUT-NOT-PUBLIC"
        raw["text"] = json.dumps(action)
        result = self.assert_rejected(r, code="UNGROUNDED_ARGUMENT")
        self.assertTrue(result["l1_pass"])
        self.assertFalse(result["l2_pass"])

    def test_eos_raw_and_server_consistency_rejections(self):
        mutations = [
            lambda raw: raw.update(raw_generated_text=raw["text"]),
            lambda raw: raw.update(output_ids=[151645, 151645]),
            lambda raw: raw.update(output_ids=[17]),
            lambda raw: raw.update(output_tokens=True),
            lambda raw: raw["server_response"].update(raw_text="fake"),
            lambda raw: raw["server_response"].update(prompt_ids_sha256="0" * 64),
        ]
        for mutate in mutations:
            r, tokenizer = with_token_contract(archived()); mutate(r["model_calls"][0]["raw_engine_response"][0])
            self.assert_rejected(r, tokenizer=tokenizer)

    def test_no_private_goal_or_future_reply_export(self):
        t = source_task(); t["private"]["goal"] = {"sentinel": "PRIVATE-NEVER-EXPORTED"}
        r = archived(); r["source_task_sha256"] = replay.digest(t)
        result = replay.replay_parallel(t, r)
        self.assertTrue(result["success"], result)
        self.assertNotIn("PRIVATE-NEVER-EXPORTED", json.dumps(result))
        self.assertNotIn('"private"', json.dumps(result["assistant_targets"]))

    def test_heldout_and_failed_record_not_exported(self):
        t = source_task(); t["split"] = "test"
        self.assert_rejected(archived(), task=t, code="TRAIN_VALIDATION_ORDER_ONLY")
        for key, value in (("status", "failed"), ("final_grounded", False), ("source_task_unchanged", False)):
            r = archived(); r[key] = value; self.assert_rejected(r)

    def test_failed_candidate_with_valid_actual_actions_stays_in_l2_funnel(self):
        for turns in (1, 2):
            r = archived(); r.update(status="failed", final_grounded=False, final=None,
                                     failure_code="INCOMPLETE_READ_BATCH")
            r["model_calls"] = r["model_calls"][:turns]
            result = self.assert_rejected(r, code="RECORDED_FAILURE_NOT_EXPORTABLE")
            self.assertTrue(result["l1_pass"])
            self.assertFalse(result["l2_pass"])
            self.assertEqual(result["serial_replay_calls"], 0)
            self.assertFalse(result["eligible_for_sft"])

    def test_nonfinite_nonstring_keys_bool_counts_and_malformed_are_safe(self):
        variants = [None, [], {}, {False: 1}, {"x": float("inf")}, {"x": 2**80}]
        for value in variants:
            self.assert_rejected(value)
        r = archived(); r["model_calls"][0]["raw_engine_response"] = [None]
        self.assert_rejected(r)


if __name__ == "__main__":
    unittest.main()
