"""Explicit fake embedding/judge controls; not evidence of BGE or LLM quality."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from agentposttrain.completion_tasks import generate_tasks
from agentposttrain.completion_clean import clean_records, parse_judgement, normalize, conversation, encode_chat
from test_completion_dialogue import complete_with_test_policy
from test_sft_encoding import FakeCharacterTokenizer


class Characters(FakeCharacterTokenizer):
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return super().apply_chat_template(messages, tools=None, tokenize=tokenize, add_generation_prompt=add_generation_prompt)

    def get_added_vocab(self):
        return {x:i for i,x in enumerate(self.all_special_tokens)}


class CompletionCleanTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks(counts={"train": 2, "validation": 1, "test": 1})[:2]
        self.records = [complete_with_test_policy(task).record() for task in self.tasks]
        self.judges = {t["task_id"]: '{"accept":true,"reason_codes":["consistent"]}' for t in self.tasks}

    def test_cosine_duplicates_actual_threshold_and_separate_funnel(self):
        vectors = {t["task_id"]:[1.,0.] for t in self.tasks}
        out = clean_records(self.tasks,self.records,vectors,self.judges)
        self.assertEqual(len(out["accepted"]),1)
        self.assertEqual(out["summary"]["rejections"],{"L3_BGE_SIMILARITY":1})
        dropped = next(d for d in out["decisions"] if not d["accepted"])
        self.assertIsNotNone(dropped["duplicate_of"])
        self.assertAlmostEqual(dropped["max_cosine"],1.)
        vectors[self.tasks[1]["task_id"]] = [0.,1.]
        self.assertEqual(len(clean_records(self.tasks,self.records,vectors,self.judges,threshold=0)["accepted"]),2)

    def test_judge_rejection_does_not_resurrect_previously_deduplicated_copy(self):
        tid = min(self.judges)
        self.judges[tid] = '{"accept":false,"reason_codes":["unclear"]}'
        vectors = {t["task_id"]:[1.,0.] for t in self.tasks}
        out = clean_records(self.tasks,self.records,vectors,self.judges)
        self.assertEqual(len(out["accepted"]),0)
        self.assertEqual(out["summary"]["rejections"],{"L3_MODEL_JUDGE":1,"L3_BGE_SIMILARITY":1})

    def test_bad_vectors_judgement_and_test_data_reject(self):
        for vector in ([True,1], [math.nan,1], [0.,0.], [math.inf]):
            with self.assertRaises(ValueError):
                normalize(vector)
        for raw in ('{"accept":1,"reason_codes":["consistent"]}', '{"accept":true,"reason_codes":["unsafe_action"]}', '{"accept":true,"reason_codes":["unknown"]}'):
            with self.assertRaises(ValueError):
                parse_judgement(raw)
        task = generate_tasks(counts={"train":1,"validation":1,"test":1})[-1]
        with self.assertRaises(ValueError):
            clean_records([task],[complete_with_test_policy(task).record()],{}, {})

    def test_forged_record_never_reaches_model_judge_or_vectors(self):
        self.records[0]["events"][0]["tool_response"]["data"]["quantity"] = 99
        second = self.tasks[1]["task_id"]
        out = clean_records(self.tasks,self.records,{second:[1.]},{second:self.judges[second]})
        self.assertEqual(out["summary"]["rejections"],{"L2_REPLAY_MISMATCH":1})

    def test_duplicates_missing_judge_dimensions_and_inputs_unchanged(self):
        before = deepcopy(self.records)
        vectors = {t["task_id"]:[1.,0.] for t in self.tasks}
        clean_records(self.tasks,self.records,vectors,self.judges)
        self.assertEqual(before,self.records)
        with self.assertRaises(ValueError):
            clean_records(self.tasks,self.records+self.records[:1],vectors,self.judges)
        with self.assertRaises(ValueError):
            clean_records(self.tasks,self.records,vectors,{})
        vectors[self.tasks[1]["task_id"]] = [1.]
        with self.assertRaises(ValueError):
            clean_records(self.tasks,self.records,vectors,self.judges)

    def test_conversation_exact_actual_context_and_masks(self):
        messages = conversation(self.tasks[0],self.records[0])
        self.assertEqual(messages[:2],self.records[0]["events"][0]["messages"][:2])
        tokenizer = Characters()
        encoded = encode_chat(messages,tokenizer,max_length=20000)
        expected = ''.join(m["content"]+tokenizer.eos_token for m in messages if m["role"]=='assistant')
        expected_ids = tokenizer._encode(expected)["input_ids"]
        self.assertEqual([x for x in encoded["labels"] if x != -100],expected_ids)
        self.assertEqual(encoded["assistant_turns"],2)
        self.assertGreater(len(encoded["input_ids"]),encoded["supervised_tokens"])

    def test_entire_example_overlength_or_reserved_marker_rejected(self):
        messages = conversation(self.tasks[0],self.records[0])
        with self.assertRaises(ValueError):
            encode_chat(messages,Characters(),max_length=8)
        messages[1]["content"] += '<|im_start|>'
        with self.assertRaises(ValueError):
            encode_chat(messages,Characters(),max_length=20000)


if __name__ == '__main__':
    unittest.main()
