"""Read real interrupted evidence; malformed controls mutate in-memory copies."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

STAGE=Path(__file__).resolve().parents[1]
ROOT=next(p for p in (STAGE,*STAGE.parents) if (p/'data/manifests/completion_protocol.json').is_file())
sys.path.insert(0,str(STAGE/'src'))
import agentposttrain.historical_replay as subject

FOLDER=ROOT/'reports/runs/completion-teacher-train-recovery-v2/sampling-01188'


class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_run=json.loads((FOLDER/'run.json').read_text(encoding='utf-8'))
        cls.receipt=json.loads((FOLDER/'interruption_observation.json').read_text(encoding='utf-8'))
        cls.run_sha=hashlib.sha256((FOLDER/'run.json').read_bytes()).hexdigest()

    def test_actual_observer_receipt_retains_unknown_exit(self):
        artifacts=subject.validate_interruption_receipt(self.receipt,self.sample_run,self.run_sha)
        self.assertIs(artifacts,self.receipt['artifacts_sha256'])
        self.assertIsNone(self.sample_run.get('exit_code'))
        self.assertEqual(self.sample_run['status'],'running')

    def test_mutated_receipt_statements_are_rejected(self):
        edits=[('original_run_sha256','0'*64),('source_unchanged',False),('actual_exit_code',1),
               ('exit_code_known',True),('producer_processes_present_at_observation',True),
               ('server_listener_present_at_observation',True),('schema_version',True),
               ('persisted_contiguous_terminal_prefix_count',True),('raw_model_outputs',0),
               ('original_run_status','failed'),('observed_at','2026-01-01T00:00:00+00:00'),
               ('observed_at','2026-12-12T03:14:18.682665')]
        for key,value in edits:
            with self.subTest(key=key):
                altered=deepcopy(self.receipt);altered[key]=value
                with self.assertRaises(ValueError):subject.validate_interruption_receipt(altered,self.sample_run,self.run_sha)

    def test_actual_exit_field_cannot_be_silently_omitted(self):
        altered=deepcopy(self.receipt);del altered['actual_exit_code']
        with self.assertRaises(ValueError):subject.validate_interruption_receipt(altered,self.sample_run,self.run_sha)

    def test_false_flags_cannot_override_recorded_live_process(self):
        for key in ('task_processes','listener'):
            with self.subTest(key=key):
                altered=deepcopy(self.receipt);altered['process_observation'][key]=[{'pid':12345}]
                with self.assertRaises(ValueError):subject.validate_interruption_receipt(altered,self.sample_run,self.run_sha)

    def test_run_source_failure_cannot_be_overridden_by_observer(self):
        run=deepcopy(self.sample_run);run['source_unchanged']=False
        with self.assertRaises(ValueError):subject.validate_interruption_receipt(self.receipt,run,self.run_sha)

    def test_self_referential_manifest_is_rejected(self):
        for name in ('run.json','interruption_observation.json'):
            with self.subTest(name=name):
                altered=deepcopy(self.receipt);altered['artifacts_sha256'][name]='a'*64
                with self.assertRaises(ValueError):subject.validate_interruption_receipt(altered,self.sample_run,self.run_sha)

    def test_unsafe_or_missing_observation_path_is_rejected(self):
        for path in (None,'../outside.txt','reports/runs/../../outside.txt','C:/outside.txt','reports/runs\\mixed.txt'):
            with self.subTest(path=path):
                altered=deepcopy(self.receipt);altered['process_observation_stdout_path']=path
                with self.assertRaises(ValueError):subject.validate_interruption_receipt(altered,self.sample_run,self.run_sha)

    def test_observation_stdout_json_must_match_exact_statement(self):
        raw=(ROOT/self.receipt['process_observation_stdout_path']).read_text(encoding='utf-8-sig')
        self.assertTrue(subject.validate_process_observation_text(raw,self.receipt))
        altered=deepcopy(self.receipt);altered['process_observation']['observed_at']='2026-12-12T11:14:17.0149878+08:00'
        with self.assertRaises(ValueError):subject.validate_process_observation_text(raw,altered)


class RealCommittedEvidenceTests(unittest.TestCase):
    def test_default_rejects_nonfinalized_running_run(self):
        with self.assertRaises(ValueError):subject.SamplingEvidence(ROOT,FOLDER)

    def test_explicit_receipt_preserves_and_replays_all_68_prefix_records(self):
        before=hashlib.sha256((FOLDER/'run.json').read_bytes()).hexdigest()
        evidence=subject.SamplingEvidence(ROOT,FOLDER,allow_partial=True)
        self.assertEqual(len(evidence.records),68)
        tasks,records,rejections=evidence.partition()
        self.assertEqual(len(records)+len(rejections),68)
        self.assertTrue(evidence.binding['observed_interruption_unknown_exit'])
        self.assertIsNone(evidence.binding['original_run_exit_code'])
        self.assertFalse(evidence.binding['exit_code_known'])
        self.assertEqual(evidence.binding['original_run_status'],'running')
        self.assertTrue(evidence.verify_current_bytes())
        self.assertEqual(before,hashlib.sha256((FOLDER/'run.json').read_bytes()).hexdigest())
        self.__class__.actual_result={'selected_prefix':68,'historical_success':sum(r['evaluation']['success'] for r in evidence.records),
            'unchanged_under_current_contract':len(records),'new_contract_rejections':len(rejections),
            'current_success_among_unchanged':sum(r['evaluation']['success'] for r in records),
            'binding':evidence.binding,'raw_batch_count':evidence.interruption_observation['raw_model_batch_count'],
            'raw_outputs':evidence.interruption_observation['raw_model_outputs']}

    def test_uncommitted_receipt_cannot_authenticate_old_run(self):
        original=subject._tree
        def without_receipt(root,commit):
            result=dict(original(root,commit));result.pop((FOLDER/'interruption_observation.json').relative_to(ROOT).as_posix(),None)
            return result
        with patch.object(subject,'_tree',side_effect=without_receipt):
            with self.assertRaises(ValueError):subject.SamplingEvidence(ROOT,FOLDER,allow_partial=True)

    def test_dirty_original_byte_digest_is_rejected_without_touching_real_file(self):
        original=subject._file_hashes
        target=FOLDER/'episodes/batch-00000.jsonl.gz'
        def different(path):
            return ('0'*64,'0'*40) if path.resolve()==target.resolve() else original(path)
        with patch.object(subject,'_file_hashes',side_effect=different):
            with self.assertRaises(ValueError):subject.SamplingEvidence(ROOT,FOLDER,allow_partial=True)

    def test_missing_committed_or_dirty_observer_stdout_is_rejected(self):
        receipt=json.loads((FOLDER/'interruption_observation.json').read_text(encoding='utf-8'))
        target=ROOT/receipt['process_observation_stdout_path']
        original_tree=subject._tree
        def without_stdout(root,commit):
            result=dict(original_tree(root,commit));result.pop(target.relative_to(ROOT).as_posix(),None)
            return result
        with patch.object(subject,'_tree',side_effect=without_stdout):
            with self.assertRaises(ValueError):subject.SamplingEvidence(ROOT,FOLDER,allow_partial=True)
        original_hash=subject._file_hashes
        def dirty_stdout(path):
            return ('0'*64,'0'*40) if path.resolve()==target.resolve() else original_hash(path)
        with patch.object(subject,'_file_hashes',side_effect=dirty_stdout):
            with self.assertRaises(ValueError):subject.SamplingEvidence(ROOT,FOLDER,allow_partial=True)

    def test_existing_completed_and_failed_partial_contracts_still_load(self):
        complete=subject.SamplingEvidence(ROOT,ROOT/'reports/runs/completion-teacher-train-v1/sampling-00000')
        failed=subject.SamplingEvidence(ROOT,ROOT/'reports/runs/completion-teacher-train-v1/sampling-01100',allow_partial=True)
        self.assertEqual(len(complete.records),100);self.assertEqual(len(failed.records),88)
        self.assertIsNone(complete.interruption_observation);self.assertIsNone(failed.interruption_observation)


if __name__=='__main__':
    result=unittest.main(exit=False,verbosity=2).result
    if getattr(RealCommittedEvidenceTests,'actual_result',None) and os.environ.get('CONTROL_ACTUAL_RESULT'):
        Path(os.environ['CONTROL_ACTUAL_RESULT']).write_text(
            json.dumps(RealCommittedEvidenceTests.actual_result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
