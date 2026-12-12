"""Explicit fake backend failure controls, not evidence of model performance."""
from pathlib import Path
import importlib.util
import json
import gzip
import sys
import tempfile
import unittest

REPO=next(parent for parent in Path(__file__).resolve().parents if (parent/'src/agentposttrain/completion_evidence.py').is_file())
sys.path.insert(0,str(REPO/'src'))
spec=importlib.util.spec_from_file_location('agentposttrain.recorded_generation',Path(__file__).resolve().parents[1]/'src/agentposttrain/recorded_generation.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class RecordedGenerationTests(unittest.TestCase):
    def read(self,folder):
        with gzip.open(Path(folder)/'sample-0.jsonl.gz','rt',encoding='utf-8') as f:return json.loads(f.readline())

    def test_partial_backend_returns_survive_a_later_failure(self):
        class Engine:
            calls=[]
            def generate(self,messages,**kwargs):
                self.calls=[{'status':'returned','response':{'raw_text':'real fixture return'}}]
                raise RuntimeError('second fixture call failed')
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):module.recorded_batch(Engine(),[[{'role':'user','content':'fixture'}]],folder,'sample-0',temperature=0.,max_new_tokens=20)
            result=self.read(folder)
            self.assertEqual(result['status'],'failed')
            self.assertEqual(result['actual_backend_records'][0]['response']['raw_text'],'real fixture return')
            self.assertNotIn('outputs',result)

    def test_invalid_model_text_is_preserved_and_existing_record_not_overwritten(self):
        class Engine:
            def generate(self,messages,**kwargs):return [{'text':'{malformed raw\n文本','finish_reason':'length'}]
        with tempfile.TemporaryDirectory() as folder:
            messages=[[{'role':'user','content':'fixture'}]]
            result=module.recorded_batch(Engine(),messages,folder,'sample-0',temperature=0.,max_new_tokens=20)
            self.assertEqual(self.read(folder)['outputs'],result)
            before=(Path(folder)/'sample-0.jsonl.gz').read_bytes()
            with self.assertRaises(ValueError):module.recorded_batch(Engine(),messages,folder,'sample-0',temperature=0.,max_new_tokens=20)
            self.assertEqual((Path(folder)/'sample-0.jsonl.gz').read_bytes(),before)

    def test_extra_return_is_retained_before_cardinality_rejection(self):
        class Engine:
            def generate(self,messages,**kwargs):return [{'text':'first'},{'text':'extra'}]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):module.recorded_batch(Engine(),[[]],folder,'sample-0',temperature=0.,max_new_tokens=20)
            self.assertEqual(len(self.read(folder)['outputs']),2)


if __name__=='__main__':unittest.main()
