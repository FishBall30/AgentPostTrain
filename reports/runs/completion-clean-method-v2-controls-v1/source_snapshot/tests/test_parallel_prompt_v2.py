"""Synthetic prompt-version controls; no model, process pool or historical edits."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
from agentposttrain import parallel_read_control as producer
from agentposttrain import parallel_replay as replay
from agentposttrain import unified_clean as cleaner
from test_parallel_replay import archived, source_task, with_token_contract

V1, V2 = 'parallel-read-episode-v1', 'parallel-read-episode-v2'
NOTICE = '；facts必须是JSON object（对象），key恰好为上述十个字段名，value逐一来自实际observations；禁止把facts写成array（数组）。'


def synthetic_v2():
    # A clearly synthetic adaptation for protocol tests, never a claimed new run.
    record = archived()
    record['schema_version'] = V2
    for call in record['model_calls']:
        call['messages'][0]['content'] += NOTICE
        call['messages_sha256'] = replay.digest(call['messages'])
    return record


class ScriptedEngine:
    """Explicit control text; not model inference or a scored real candidate."""
    def __init__(self, *, array=False):
        record = archived()
        self.outputs = [json.loads(c['raw_engine_response'][0]['text']) for c in record['model_calls']]
        if array:
            self.outputs[1]['facts'] = list(self.outputs[1]['facts'].values())
        self.requests = []

    def generate(self, messages, **kwargs):
        index = len(self.requests)
        self.requests.append(deepcopy(messages[0]))
        return [{'text': json.dumps(self.outputs[index]), 'finish_reason': 'stop'}]


class FakeExecutor:
    def __init__(self, *args, **kwargs):
        pass

    def execute(self, action):
        return deepcopy(archived()['batch'])


class ParallelPromptVersionControls(unittest.TestCase):
    def test_v1_prompt_bytes_unchanged_and_v2_only_appends_public_format(self):
        first, public, specs = replay.initial_messages(source_task())
        self.assertEqual(first, archived()['model_calls'][0]['messages'])
        second, new_public, new_specs = replay.initial_messages(source_task(), V2)
        self.assertEqual(second[0]['content'], first[0]['content'] + NOTICE)
        self.assertEqual(second[1:], first[1:])
        self.assertEqual((public, specs), (new_public, new_specs))
        self.assertNotIn('700', NOTICE)
        self.assertNotIn('CONTROL-TRAIN', NOTICE)

    def test_v2_producer_matches_independent_reconstruction_without_pool(self):
        task = source_task()
        task['private']['goal'] = {'private_sentinel': 'DO-NOT-SHOW-THIS'}
        engine = ScriptedEngine()
        with patch.object(producer, 'ParallelReadExecutor', FakeExecutor):
            record = producer.run_parallel_episode(task, engine)
        self.assertEqual(record['schema_version'], V2)
        self.assertEqual(record['status'], 'completed')
        self.assertEqual(engine.requests[0], replay.initial_messages(task, V2)[0])
        self.assertNotIn('DO-NOT-SHOW-THIS', json.dumps(engine.requests))
        self.assertEqual(len(engine.requests), 2)

    def test_v1_and_v2_exact_prompts_replay_and_version_switch_without_prompt_rejects(self):
        for record in (archived(), synthetic_v2()):
            self.assertTrue(replay.replay_parallel(source_task(), record)['success'])
            changed = deepcopy(record)
            changed['schema_version'] = V2 if record['schema_version'] == V1 else V1
            self.assertIn('MODEL_INPUT_MISMATCH', replay.replay_parallel(source_task(), changed)['reason_codes'])
        changed = archived()
        changed['schema_version'] = 'parallel-read-episode-v99'
        self.assertIn('RECORD_VERSION', replay.replay_parallel(source_task(), changed)['reason_codes'])

    def test_array_facts_still_fail_both_producer_and_replayer(self):
        with patch.object(producer, 'ParallelReadExecutor', FakeExecutor):
            record = producer.run_parallel_episode(source_task(), ScriptedEngine(array=True))
        self.assertEqual(record['failure_code'], 'FINAL_FIELDS')
        for record in (archived(), synthetic_v2()):
            raw = record['model_calls'][1]['raw_engine_response'][0]
            value = json.loads(raw['text'])
            value['facts'] = list(value['facts'].values())
            raw['text'] = json.dumps(value)
            self.assertIn('FINAL_FIELDS', replay.replay_parallel(source_task(), record)['reason_codes'])

    def test_v2_exact_raw_targets_still_require_all_export_gates(self):
        record, tokenizer = with_token_contract(synthetic_v2())
        result = replay.replay_parallel(source_task(), record, tokenizer=tokenizer,
                                       expected_record_sha256=replay.digest(record), model_provenance_verified=True)
        self.assertTrue(result['eligible_for_sft'])
        self.assertEqual([x['raw_response'] for x in result['assistant_targets']],
                         [c['raw_engine_response'][0]['text'] for c in record['model_calls']])
        self.assertTrue(all(x['supervise_last_only'] for x in result['assistant_targets']))

    def _load_control(self, record):
        task = source_task()
        record, tokenizer = with_token_contract(record)
        for call in record['model_calls']:
            call['raw_engine_response'][0]['server_response']['identity_sha256'] = 'synthetic-server'
        # Authentication deliberately mocked to isolate the loader's primary
        # version gate; these are not authentic teacher/provenance test results.
        class SyntheticEvidence:
            run = {'model': {}, 'task_count': 1, 'source_task_manifest_sha256': cleaner.digest([task]), 'split': 'train'}
            binding = {'run_sha256': 'synthetic-authentication-control'}
            def verify_current_bytes(self):
                return True
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'episodes').mkdir()
            (folder/'source_tasks.private.jsonl').write_text(json.dumps(task)+'\n', encoding='utf-8')
            (folder/'episodes/000.json').write_text(json.dumps(record), encoding='utf-8')
            with patch.object(cleaner, 'CommittedRun', return_value=SyntheticEvidence()), \
                 patch.object(cleaner, 'verify_teacher_identity', return_value='synthetic-server'):
                return cleaner.load_parallel_candidates(folder, folder, tokenizer, {})[0]

    def test_primary_cleaner_rejects_v1_success_and_failure_instead_of_cherry_picking(self):
        for status in ('completed', 'failed'):
            record = archived()
            record.update(status=status, final_grounded=status == 'completed')
            with self.assertRaisesRegex(ValueError, 'primary parallel cleaning requires frozen v2'):
                self._load_control(record)

    def test_primary_cleaner_accepts_v2_but_preserves_v2_failures(self):
        self.assertTrue(self._load_control(synthetic_v2())[0]['l2_pass'])
        record = synthetic_v2()
        record.update(status='failed', final_grounded=False)
        result = self._load_control(record)[0]
        self.assertFalse(result['l2_pass'])
        self.assertEqual(result['initial_stage'], 'L2_EXECUTION_OR_FACTS')


if __name__ == '__main__':
    unittest.main(verbosity=2)
