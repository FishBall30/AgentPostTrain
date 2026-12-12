"""Input provenance and CLI failure contracts; no model or network calls."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('day4_cli',ROOT/'scripts/run_day4.py')
MODULE=importlib.util.module_from_spec(spec)
spec.loader.exec_module(MODULE)


class Day4InputTests(unittest.TestCase):
    def test_actual_pinned_source_and_original_splits(self):
        manifest,hashes,tasks,accepted,reference,no_retry=MODULE.load_inputs(ROOT/'data/manifests/day4_inputs.json')
        self.assertEqual(len(hashes),8)
        self.assertEqual([len(v) for v in (tasks,accepted,reference,no_retry)],[36]*4)
        self.assertEqual({t['scenario_family'] for t in tasks if t['split']=='train'},
                         {'lookup','missing_order','change_success'})
        self.assertEqual(manifest['source_code_commit'],'ec3250333565395d7c4a410ab786e709bcc01b1e')

    def test_manifest_tampering_rejected_without_mutating_inputs(self):
        original=json.loads((ROOT/'data/manifests/day4_inputs.json').read_text())
        changes=[]
        bad=deepcopy(original);bad['files']['accepted_train.jsonl']['sha256']='0'*64;changes.append(bad)
        bad=deepcopy(original);bad['files']['accepted_train.jsonl']['size_bytes']=True;changes.append(bad)
        bad=deepcopy(original);bad['source_code_commit']='a'*40;changes.append(bad)
        bad=deepcopy(original);bad['files']['accepted_train.jsonl']=deepcopy(bad['files']['accepted_test.jsonl']);changes.append(bad)
        bad=deepcopy(original);bad['files']['accepted_train.jsonl']['path']='../outside.jsonl';changes.append(bad)
        before={v['path']:MODULE.sha(ROOT/v['path']) for v in original['files'].values()}
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'manifest.json'
            for value in changes:
                path.write_text(json.dumps(value),encoding='utf-8')
                with self.subTest(value=value):
                    with self.assertRaises((ValueError,FileNotFoundError)):MODULE.load_inputs(path)
        self.assertEqual(before,{p:MODULE.sha(ROOT/p) for p in before})

    def test_configuration_types_split_and_padding_bound(self):
        default=json.loads((ROOT/'configs/day4.json').read_text())
        cases=[('max_length',True),('max_length',0),('max_length',4097),('training_split','test'),
               ('packing',True),('model_training',True),('pad_to_multiple_of',0),('unknown',1)]
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'config.json'
            for key,value in cases:
                bad={**default,key:value};path.write_text(json.dumps(bad),encoding='utf-8')
                with self.subTest(key=key,value=value):
                    with self.assertRaises(ValueError):MODULE.load_config(path)

    def test_duplicate_keys_and_nonfinite_json_rejected(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'input.json'
            for text in ('{"a":1,"a":2}','{"a":NaN}','{"a":Infinity}'):
                path.write_text(text,encoding='utf-8')
                with self.assertRaises(ValueError):MODULE.read_json(path)

    def test_existing_output_is_not_overwritten(self):
        with TemporaryDirectory() as temporary:
            out=Path(temporary)/'old';out.mkdir()
            marker=out/'keep.txt';marker.write_bytes(b'old evidence')
            result=subprocess.run([sys.executable,str(ROOT/'scripts/run_day4.py'),'--output',str(out)],
                                  cwd=temporary,capture_output=True,timeout=30)
            self.assertEqual(result.returncode,2)
            self.assertEqual(marker.read_bytes(),b'old evidence')
            self.assertFalse((out/'summary.json').exists())

    def test_bad_config_fails_before_tokenizer_and_writes_no_summary(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'bad.json';path.write_text('{}',encoding='utf-8')
            out=Path(temporary)/'output'
            result=subprocess.run([sys.executable,str(ROOT/'scripts/run_day4.py'),'--output',str(out),
                    '--config',str(path),'--tokenizer-dir',str(Path(temporary)/'absent')],
                    cwd=temporary,capture_output=True,timeout=30)
            self.assertEqual(result.returncode,2)
            self.assertIn(b'configuration',result.stderr)
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
