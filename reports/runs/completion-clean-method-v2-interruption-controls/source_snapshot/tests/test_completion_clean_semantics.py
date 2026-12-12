"""Pure CPU method controls and committed raw-payload compatibility, no model score."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_clean_semantics import semantic_record, normalize_public, JUDGE_V1, JUDGE_V2
from agentposttrain.completion_tasks import generate_tasks
from agentposttrain.unified_clean import clean_union
from test_unified_clean import candidate, ACCEPT, REJECT


def item(events=None):
    return {"candidate_id": "fixture-only", "variant": "serial_dialogue", "record_sha256": "fixture",
        "source_run_sha256": "fixture", "judge_payload": {"request": {"instruction": "查询订单", "slots": {"order_id": "O0123456789", "quantity": 2}},
            "events": events or [{"action": {"kind": "tool", "tool": "get_order", "arguments": {"order_id": "O0123456789"}},
                 "tool_response": {"ok": True, "error": None}},
                {"action": {"kind": "final", "status": "success", "facts": {"order_id": "O0123456789", "quantity": 2}}}]}}


class SemanticsControls(unittest.TestCase):
    def test_opaque_id_rename_does_not_manufacture_diversity(self):
        a = item(); b = json.loads(json.dumps(a).replace("O0123456789", "Oabcdef0123"))
        left, right = semantic_record(a), semantic_record(b)
        self.assertEqual(left["comparison_key"], right["comparison_key"])
        self.assertEqual(left["semantic_text"], right["semantic_text"])
        self.assertEqual(normalize_public("NTORDER012345abcdef REQ0123456789 TRACK-O0123456789"), "<业务标识1> <业务标识2> <业务标识3>")

    def test_aliases_preserve_same_vs_different_entities_across_request_and_path(self):
        a = item(); b = deepcopy(a)
        b["judge_payload"]["events"][-1]["action"]["facts"]["order_id"] = "Pabcdef0123"
        left, right = semantic_record(a), semantic_record(b)
        self.assertEqual(left["comparison_key"], right["comparison_key"])
        self.assertNotEqual(left["semantic_text"], right["semantic_text"])
        self.assertNotIn("<业务标识2>", left["semantic_text"])
        self.assertIn("<业务标识2>", right["semantic_text"])
        self.assertEqual(normalize_public("O0123456789 Pabcdef0123 O0123456789"), "<业务标识1> <业务标识2> <业务标识1>")

    def test_quantity_changes_text_not_behavior_group(self):
        a = item(); b = deepcopy(a); b["judge_payload"]["request"]["slots"]["quantity"] = 3
        self.assertEqual(semantic_record(a)["comparison_key"], semantic_record(b)["comparison_key"])
        self.assertNotEqual(semantic_record(a)["semantic_text"], semantic_record(b)["semantic_text"])

    def test_private_family_and_target_never_read_or_mutated(self):
        a = item(); b = deepcopy(a); b["task"] = {"private": {"goal": "DO NOT READ"}, "family": "another", "split": "test"}
        before = deepcopy(b)
        self.assertEqual(semantic_record(a), semantic_record(b)); self.assertEqual(before, b)

    def test_ask_slot_order_and_json_key_order_are_not_groups(self):
        a = item([{"action": {"kind": "ask", "slots": ["order_id", "target_sku"]}}])
        b = deepcopy(a); b["judge_payload"]["events"][0]["action"] = {"slots": ["target_sku", "order_id"], "kind": "ask"}
        self.assertEqual(semantic_record(a)["comparison_key"], semantic_record(b)["comparison_key"])
        self.assertEqual(semantic_record(a)["semantic_text"], semantic_record(b)["semantic_text"])

    def test_retry_error_ask_and_actual_update_are_distinct_programs(self):
        original = item(); variants = []
        retry = deepcopy(original); retry["judge_payload"]["events"][0]["tool_response"] = {"ok": False, "error": {"code": "EXECUTION_UNKNOWN"}}
        variants.append(retry)
        ask = deepcopy(original); ask["judge_payload"]["events"].insert(0, {"action": {"kind": "ask", "slots": ["order_id"]}, "user_reply": {"order_id": "O0123456789"}})
        variants.append(ask)
        update = deepcopy(original); update["judge_payload"]["events"][0]["user_update"] = {"instruction": "改为取消"}
        variants.append(update)
        keys = [semantic_record(c)["comparison_key"] for c in [original] + variants]
        self.assertEqual(len(set(keys)), 4)

    def test_all_642_committed_actual_payloads_have_recomputable_semantics(self):
        path = ROOT / "reports/runs/completion-unified-clean-v1/completion-unified-clean-v1-execution/judge.raw.jsonl.gz"
        records = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf8")]
        self.assertEqual(len(records), 642)
        for row in records:
            self.assertEqual(row["messages"][0]["content"], JUDGE_V1)
            cid = row["candidate_id"]
            c = {"candidate_id": cid, "variant": cid.split("::")[1], "record_sha256": "control-only",
                 "source_run_sha256": "control-only", "judge_payload": json.loads(row["messages"][1]["content"])}
            output = semantic_record(c)
            self.assertTrue(output["semantic_text"]); self.assertEqual(len(output["comparison_key"]), 64)
            if c["variant"] == "parallel_order_shipping_payment":
                reversed_c = deepcopy(c)
                raw = reversed_c["judge_payload"]["actual_model_outputs"][0][0]
                parsed = json.loads(raw); parsed["calls"].reverse()
                reversed_c["judge_payload"]["actual_model_outputs"][0][0] = json.dumps(parsed)
                reversed_c["judge_payload"]["actual_read_observations"].reverse()
                other = semantic_record(reversed_c)
                self.assertEqual(output["comparison_key"], other["comparison_key"])
                self.assertEqual(output["semantic_text"], other["semantic_text"])

    def test_true_same_group_duplicate_stays_filtered_after_rejected_representative(self):
        tasks = [t for t in generate_tasks() if t["split"] == "train"][:3]
        rows = sorted([candidate(t) for t in tasks], key=lambda c: c["candidate_id"])
        ids = [c["candidate_id"] for c in rows]
        result = clean_union(rows, {i: [1., 0.] for i in ids}, {ids[0]: REJECT, ids[1]: ACCEPT, ids[2]: ACCEPT},
                             comparison_keys={ids[0]: "same", ids[1]: "same", ids[2]: "distinct_actual_program"})
        self.assertEqual([d["stage"] for d in result["decisions"]], ["L3_MODEL_JUDGE", "L3_BGE_SIMILARITY", "accepted"])

    def test_group_key_coverage_cannot_silently_skip_any_l2_candidate(self):
        row = candidate(generate_tasks()[0]); cid = row["candidate_id"]
        for keys in ({}, {cid: ""}, {cid: "valid", "extra": "invalid"}):
            with self.assertRaises(ValueError):
                clean_union([row], {cid: [1., 0.]}, {cid: ACCEPT}, comparison_keys=keys)

    def test_judge_clarification_is_explicit_and_not_old_score_reuse(self):
        self.assertNotEqual(JUDGE_V1, JUDGE_V2)
        for clause in ("而不是评判或执行", "UNSUPPORTED_OPERATION", "ask即终态", "问错信息", "独立判断"):
            self.assertIn(clause, JUDGE_V2)

    def test_authentic_baseline_judge_identity_has_explicit_original_field(self):
        from agentposttrain.historical_replay import CommittedRun
        folder = ROOT / "reports/runs/completion-unified-clean-v1/completion-unified-clean-v1-execution"
        evidence = CommittedRun(ROOT, folder, model_field="judge_model")
        self.assertNotIn("model", evidence.run)
        self.assertEqual(evidence.binding["model"], evidence.run["judge_model"])
        self.assertEqual(evidence.binding["original_model_field"], "judge_model")
        self.assertTrue(evidence.verify_current_bytes())
        with self.assertRaises(ValueError):
            CommittedRun(ROOT, ROOT / "reports/runs/completion-teacher-validation-v1/sampling", model_field="judge_model")
        with self.assertRaises(ValueError):
            CommittedRun(ROOT, folder, model_field="untrusted_arbitrary_field")


if __name__ == "__main__":
    unittest.main()
