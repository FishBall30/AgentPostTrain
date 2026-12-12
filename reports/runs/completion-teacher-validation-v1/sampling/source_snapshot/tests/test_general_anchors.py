"""Hand-calculated fixed answers and fail-closed formatting, no model calls."""
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from agentposttrain.general_anchors import build_anchors,public_messages,grade
from agentposttrain.completion_tasks import canonical
from clean_completion import GENERAL_TOPICS


class AnchorTests(unittest.TestCase):
    def test_frozen_count_categories_and_training_prompt_separation(self):
        rows=build_anchors()
        self.assertEqual(len(rows),24);self.assertEqual(len({x['anchor_id'] for x in rows}),24)
        for category in ('arithmetic','structured_reading','logic','instruction'):
            self.assertEqual(sum(r['category']==category for r in rows),6)
        self.assertTrue(all(not any(topic in r['prompt'] for topic in GENERAL_TOPICS) for r in rows))

    def test_known_answers_and_type_sensitive_matching(self):
        rows={r['anchor_id']:r for r in build_anchors()}
        self.assertEqual(rows['A04']['expected_answer'],83%9)
        self.assertEqual(rows['I03']['expected_answer'],'banana'.count('a'))
        self.assertEqual(rows['I06']['expected_answer'],[-2,0,2])
        for row in rows.values():self.assertTrue(grade(row,canonical({'answer':row['expected_answer']}))['correct'])
        self.assertFalse(grade(rows['L04'],'{"answer":true}')['correct'])
        self.assertFalse(grade(rows['L04'],'{"answer":1.0}')['correct'])
        self.assertFalse(grade(rows['L04'],'{"answer":"1"}')['correct'])

    def test_malformed_duplicate_extra_and_truncated_answers_rejected(self):
        row=build_anchors()[0]
        for raw in ('```json\n{"answer":95}\n```','{"answer":95,"answer":95}','{"answer":95,"reason":"x"}','{"answer":NaN}'):
            with self.subTest(raw=raw):self.assertFalse(grade(row,raw)['valid_format'])
        self.assertFalse(grade(row,'{"answer":95}','length')['correct'])

    def test_expected_field_never_given_to_model_and_copies_are_independent(self):
        row=build_anchors()[0];messages=public_messages(row)
        self.assertEqual(set(messages[1]),{'role','content'})
        self.assertEqual(messages[1]['content'],row['prompt'])
        self.assertNotIn('expected_answer',canonical(messages))
        row['expected_answer']=-1;self.assertEqual(build_anchors()[0]['expected_answer'],95)


class FrozenProtocolTests(unittest.TestCase):
    def test_task_and_anchor_hashes_match_pretraining_protocol(self):
        import json
        from agentposttrain.completion_tasks import generate_tasks,digest
        manifest=json.loads((ROOT/'data/manifests/completion_protocol.json').read_text(encoding='utf-8'))
        tasks=generate_tasks()
        for split in ('train','validation','test'):
            selected=[t for t in tasks if t['split']==split]
            self.assertEqual(manifest['tasks'][split],{'count':len(selected),'sha256':digest(selected)})
        self.assertEqual(manifest['general_anchors']['sha256'],digest(build_anchors()))
        self.assertEqual(manifest['framework']['sha256'],digest([t for t in tasks if t['split']=='validation'][:26]))


if __name__=='__main__':unittest.main()
