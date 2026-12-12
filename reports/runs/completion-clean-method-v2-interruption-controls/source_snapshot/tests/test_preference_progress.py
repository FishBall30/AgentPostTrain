"""Failure-ledger controls with explicit doubles; no training/model evidence."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
spec = importlib.util.spec_from_file_location('preference_progress_control', ROOT / 'scripts/sample_preferences.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class EngineDouble:
    tokenizer = None
    def metadata(self): return {'scope': 'explicit control double', 'identity': 'CONTROL-ONLY'}


class PreferenceProgressTests(unittest.TestCase):
    def test_second_group_failure_retains_first_group_and_model_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / 'sft-control.json'
            source.write_text('{"scope":"control only"}', encoding='utf8')
            output = base / 'run'
            argv = ['sample_preferences.py', '--output', str(output), '--sft-run', str(source),
                    '--train-tasks', '2', '--validation-tasks', '1', '--backend', 'vllm']
            fake_pair = {'pairs': [], 'decisions': [{'eligible': False, 'reason': 'control identical outcomes'}],
                         'summary': {'successes': 0, 'pairs': 0}}
            with patch.object(sys, 'argv', argv), \
                 patch.object(entry, 'source_identity', return_value={'working_tree_clean': True, 'source_manifest': {}, 'code_commit': 'CONTROL'}), \
                 patch.object(entry, 'verify_source', return_value=True), \
                 patch.object(entry, 'verified_adapter', return_value=base), \
                 patch.object(entry, 'LocalVLLMModel', return_value=EngineDouble()), \
                 patch.object(entry, 'sample_tasks', side_effect=[([], []), RuntimeError('deliberate second-group outage')]), \
                 patch.object(entry, 'build_pairs', return_value=fake_pair), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = entry.main()
            record = json.loads((output / 'run.json').read_text(encoding='utf8'))
            first = json.loads((output / 'rollouts/group-0000/group_result.json').read_text(encoding='utf8'))
            self.assertEqual(code, 1)
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(record['error'], 'deliberate second-group outage')
            self.assertEqual(record['model']['identity'], 'CONTROL-ONLY')
            self.assertEqual(record['completed_groups'], 1)
            self.assertEqual(record['completed_rollouts'], 4)
            self.assertEqual(record['planned_task_count'], 3)
            self.assertEqual(record['completed_encoded_pairs'], {'train': 0, 'validation': 0})
            self.assertEqual(first['decisions'], fake_pair['decisions'])
            self.assertEqual(first['encoded_pairs'], [])
            self.assertFalse((output / 'pairs.jsonl.gz').exists())


if __name__ == '__main__': unittest.main()
