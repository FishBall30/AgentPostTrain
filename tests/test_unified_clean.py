"""CPU-only boundary tests; no scripted candidate is a model quality sample."""
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import sys
import unittest

STAGING = Path(__file__).resolve().parents[1]
ROOT = next(p for p in (STAGING, *STAGING.parents) if (p / "data/manifests/completion_protocol.json").is_file())
POLICY = STAGING
sys.path.insert(0, str(POLICY / "src"))
import agentposttrain
agentposttrain.__path__.extend([str(STAGING / "src/agentposttrain"), str(ROOT / "src/agentposttrain")])
from agentposttrain.completion_tasks import generate_tasks, digest
from agentposttrain.unified_clean import (SERIAL, PARALLEL, candidate_id, validate_candidates,
    verify_teacher_identity, verify_serial_tokens, clean_union, encode_target, general_count, export_views,
    load_serial_candidates)
from agentposttrain.unified_clean import NO_TOOL
from agentposttrain.no_tool import generate_no_tool_tasks

ACCEPT = '{"accept":true,"reason_codes":["consistent"]}'
REJECT = '{"accept":false,"reason_codes":["unclear"]}'


def candidate(task, variant=SERIAL, stage=None):
    return {"candidate_id": candidate_id(task, variant), "task": deepcopy(task), "variant": variant,
            "record_sha256": "scripted fixture, not model evidence", "source_run_sha256": "test-only",
            "initial_stage": stage, "l1_pass": None if stage == "NEW_CONTRACT_REJECTION" else True,
            "l2_pass": stage is None}


class IdentityAndSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate_tasks()
        cls.train = [t for t in cls.tasks if t["split"] == "train"]
        cls.validation = [t for t in cls.tasks if t["split"] == "validation"]

    def complete(self):
        serial = [candidate(t) for t in self.tasks if t["split"] != "test"]
        parallel = [candidate(t, PARALLEL) for split in ("train", "validation")
                    for t in [t for t in self.tasks if t["split"] == split and t["family"] == "order"][:8]]
        return serial + parallel + [candidate(t, NO_TOOL) for t in generate_no_tool_tasks() if t['split'] != 'test']

    def test_complete_coverage_counts_variants_not_independent_accounts(self):
        summary = validate_candidates(self.complete(), require_complete=True)
        self.assertEqual(summary["candidate_count"], 1640)
        self.assertEqual(summary["unique_source_tasks"], 1624)
        self.assertEqual(summary["shared_source_task_count"], 16)

    def test_full_coverage_cannot_be_satisfied_by_duplicate_or_missing_rows(self):
        rows = self.complete()
        with self.assertRaises(ValueError):
            validate_candidates(rows[:-1], require_complete=True)
        with self.assertRaises(ValueError):
            validate_candidates(rows + [deepcopy(rows[0])])

    def test_same_task_variant_cannot_change_private_fixture(self):
        a = candidate(self.train[0]); b = candidate(self.train[0], PARALLEL)
        key = next(iter(b["task"]["private"]["fixture"]["inventory"]))
        b["task"]["private"]["fixture"]["inventory"][key] += 1
        with self.assertRaises(ValueError):
            validate_candidates([a, b])

    def test_cross_split_account_or_identifier_overlap_is_rejected(self):
        a = candidate(self.train[0]); b = candidate(self.validation[0])
        b["task"]["group_id"] = a["task"]["group_id"]
        with self.assertRaises(ValueError):
            validate_candidates([a, b])
        b = candidate(self.validation[0]); b["task"]["private"]["fixture"] = deepcopy(a["task"]["private"]["fixture"])
        with self.assertRaises(ValueError):
            validate_candidates([a, b])

    def test_test_task_cannot_enter_union(self):
        with self.assertRaises(ValueError):
            validate_candidates([candidate(next(t for t in self.tasks if t["split"] == "test"))])

    def test_joint_dedup_across_variants_and_no_cross_split_dedup(self):
        rows = [candidate(self.train[0]), candidate(self.train[0], PARALLEL), candidate(self.validation[0])]
        vectors = {r["candidate_id"]: [1, 0] for r in rows}
        results = clean_union(list(reversed(rows)), vectors, {r["candidate_id"]: ACCEPT for r in rows})
        self.assertEqual(len(results["accepted"]), 2)
        duplicate = next(d for d in results["decisions"] if d["stage"] == "L3_BGE_SIMILARITY")
        self.assertEqual(duplicate["candidate_id"], candidate_id(self.train[0], SERIAL))
        self.assertEqual(duplicate["duplicate_of"], candidate_id(self.train[0], PARALLEL))
        self.assertIn(candidate_id(self.validation[0], SERIAL), {c["candidate_id"] for c in results["accepted"]})

    def test_judge_rejected_representative_does_not_resurrect_duplicate(self):
        rows = sorted([candidate(self.train[0]), candidate(self.train[1])], key=lambda c: c["candidate_id"])
        vectors = {r["candidate_id"]: [1, 0] for r in rows}
        judges = {rows[0]["candidate_id"]: REJECT, rows[1]["candidate_id"]: ACCEPT}
        result = clean_union(rows, vectors, judges)
        self.assertEqual(len(result["accepted"]), 0)
        self.assertEqual([d["stage"] for d in result["decisions"]], ["L3_MODEL_JUDGE", "L3_BGE_SIMILARITY"])

    def test_cosine_threshold_strictly_greater_and_order_independent(self):
        rows = sorted([candidate(self.train[0]), candidate(self.train[1])], key=lambda c: c["candidate_id"])
        vectors = {rows[0]["candidate_id"]: [1, 0], rows[1]["candidate_id"]: [.92, math.sqrt(1 - .92 ** 2)]}
        judges = {r["candidate_id"]: ACCEPT for r in rows}
        a = clean_union(rows, vectors, judges); b = clean_union(list(reversed(rows)), vectors, judges)
        self.assertEqual(a["decisions"], b["decisions"])
        self.assertEqual(a["decisions"][1]["max_cosine"], .92)
        self.assertEqual(len(a["accepted"]), 2)
        vectors[rows[1]["candidate_id"]] = [.921, math.sqrt(1 - .921 ** 2)]
        self.assertEqual(len(clean_union(rows, vectors, judges)["accepted"]), 1)

    def test_legitimate_historical_rejection_is_separate_not_forgery(self):
        a = candidate(self.train[0], stage="NEW_CONTRACT_REJECTION")
        a["contract_delta"] = {"original_contract_replay_consistent": True, "new_contract_rejection": True}
        result = clean_union([a], {}, {})
        self.assertEqual(result["summary"]["new_contract_rejections"], 1)
        self.assertEqual(result["summary"]["l1_scored"], 0)
        self.assertFalse(any("forg" in key for key in result["summary"]))

    def test_missing_embedding_judge_or_extra_unknown_identity_rejected(self):
        a = candidate(self.train[0]); cid = a["candidate_id"]
        for vectors, judges in (({}, {cid: ACCEPT}), ({cid: [1, 0]}, {}), ({cid: [1, 0], "extra": [1, 0]}, {cid: ACCEPT})):
            with self.subTest(vectors=list(vectors), judges=list(judges)), self.assertRaises(ValueError):
                clean_union([a], vectors, judges)

    def test_general_fraction_uses_encoded_rows_including_parallel_turns(self):
        task_rows = 30 + 8 * 2
        amount = general_count(task_rows)
        self.assertTrue(.15 <= amount / (task_rows + amount) <= .20)
        self.assertNotEqual(amount, general_count(30 + 8))
        for invalid in (True, 0, -1, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                general_count(invalid)


class RealTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "artifacts/models/qwen7b"), local_files_only=True, trust_remote_code=False, use_fast=True)
        cls.messages = [{"role": "system", "content": "Strict JSON output."},
                        {"role": "user", "content": "Read three sources."},
                        {"role": "assistant", "content": '{"kind": "parallel", "calls": []}'},
                        {"role": "user", "content": '{"observations":{"status":"paid"}}'},
                        {"role": "assistant", "content": '{  "kind":"final", "facts":{"status":"paid"}  }'}]

    def test_parallel_context_canonical_assistant_is_never_supervised(self):
        example = encode_target(self.messages, self.tokenizer, last_only=True)
        prefix = self.tokenizer.apply_chat_template(self.messages[:-1], tokenize=True, return_dict=False, add_generation_prompt=True)
        self.assertTrue(all(x == -100 for x in example["labels"][:len(prefix)]))
        learned = self.tokenizer.decode([x for x in example["labels"] if x != -100], skip_special_tokens=False)
        self.assertEqual(learned, self.messages[-1]["content"] + "<|im_end|>")
        self.assertEqual(example["assistant_turns"], 1)
        self.assertEqual(example["context_assistant_turns"], 2)

    def test_serial_keeps_all_raw_assistant_targets(self):
        example = encode_target(self.messages, self.tokenizer)
        learned = self.tokenizer.decode([x for x in example["labels"] if x != -100], skip_special_tokens=False)
        self.assertEqual(learned, self.messages[2]["content"] + "<|im_end|>" + self.messages[4]["content"] + "<|im_end|>")
        self.assertEqual(example["assistant_turns"], 2)

    def test_full_context_over_limit_rejected_without_slicing(self):
        with self.assertRaisesRegex(ValueError, "MAX_LENGTH_EXCEEDED"):
            encode_target(self.messages, self.tokenizer, last_only=True, max_length=4)

    def test_parallel_views_use_each_actual_raw_target_and_exact_request(self):
        task = generate_tasks(counts={"train": 1, "validation": 1, "test": 1})[0]
        item = candidate(task, PARALLEL)
        targets = [{"turn_index": 0, "messages": self.messages[:2], "raw_response": '{ "kind" : "parallel", "calls": [] }'},
                   {"turn_index": 1, "messages": self.messages[:4], "raw_response": self.messages[-1]["content"]}]
        item["parallel_replay"] = {"eligible_for_sft": True, "assistant_targets": targets}
        views = export_views(item)
        self.assertEqual(views[0]["messages"][-1]["content"], targets[0]["raw_response"])
        self.assertNotEqual(views[0]["messages"][-1]["content"], views[1]["messages"][2]["content"])
        self.assertTrue(all(v["last_only"] for v in views))

    def test_actual_committed_serial_tokens_and_identity_recompute(self):
        folder = ROOT / "reports/runs/completion-teacher-train-v1/sampling-00000"
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        manifest = json.loads((ROOT / "data/manifests/completion_qwen7b.json").read_text(encoding="utf-8"))
        identity = verify_teacher_identity(run["model"], manifest)
        with gzip.open(sorted((folder / "episodes").glob("*.gz"))[0], "rt", encoding="utf-8") as stream:
            row = next(json.loads(line) for line in stream if json.loads(line)["evaluation"]["success"])
        verify_serial_tokens(row, self.tokenizer, identity)
        bad = deepcopy(row); bad["events"][0]["model_metadata"]["server_response"]["identity_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            verify_serial_tokens(bad, self.tokenizer, identity)
        bad = deepcopy(row); bad["events"][0]["raw_response"] += " "
        with self.assertRaises(ValueError):
            verify_serial_tokens(bad, self.tokenizer, identity)
        bad_model = deepcopy(run["model"]); bad_model["adapter_files_sha256"] = {"weights": "unverified"}
        with self.assertRaises(ValueError):
            verify_teacher_identity(bad_model, manifest)

    def test_real_committed_hundred_inputs_preserve_new_contract_denominator(self):
        folder = ROOT / "reports/runs/completion-teacher-train-v1/sampling-00000"
        manifest = json.loads((ROOT / "data/manifests/completion_qwen7b.json").read_text(encoding="utf-8"))
        rows, evidence = load_serial_candidates(ROOT, folder, self.tokenizer, manifest)
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r["candidate_id"] for r in rows}), 100)
        self.assertTrue(all(r["variant"] == SERIAL for r in rows))
        self.assertTrue(all(r["l1_pass"] is None for r in rows if r["initial_stage"] == "NEW_CONTRACT_REJECTION"))
        self.assertTrue(all("conversation" in r for r in rows if r["initial_stage"] is None))
        self.assertTrue(evidence.verify_current_bytes())


if __name__ == "__main__":
    unittest.main()
