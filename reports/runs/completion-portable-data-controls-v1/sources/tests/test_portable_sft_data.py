"""CPU serialization/identity controls; no tokenizer, model or GPU run."""
from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not all(importlib.util.find_spec(name) for name in ('datasets', 'pyarrow')):
    raise unittest.SkipTest('optional pinned datasets/pyarrow environment required')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from datasets import Dataset, DatasetDict, load_from_disk
from agentposttrain.model_assets import sha256
from agentposttrain.portable_sft_data import (
    COLUMNS, SFT_PROFILE_CONTRACT, materialize_sft_data, resolve_tokenized_directory,
    serialization_versions, validate_source, verify_profile_dataset_binding, verify_tokenized_directory,
)
import importlib.metadata


class PortableSFTTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / 'public'; self.data.mkdir()
        self.rows = {
            'train': [{'input_ids': [1, 10+i, 2], 'attention_mask': [1, 1, 1],
                       'labels': [-100, 10+i, 2]} for i in range(3)],
            'validation': [{'input_ids': [1, 20+i, 2], 'attention_mask': [1, 1, 1],
                            'labels': [-100, 20+i, 2]} for i in range(2)],
        }
        original = self.root / 'original'
        DatasetDict({s: Dataset.from_list(rows) for s, rows in self.rows.items()}).save_to_disk(str(original))
        self.source = {'status': 'completed', 'exit_code': 0, 'source_unchanged': True,
                       'tokenized_path': str(self.root / 'absent-historical-machine'),
                       'tokenized_sha256': {p.relative_to(original).as_posix(): sha256(p) for p in original.rglob('*') if p.is_file()},
                       'packages': {k: importlib.metadata.version(k) for k in ('datasets', 'pyarrow')},
                       'train_examples': 3, 'validation_examples': 2, 'artifacts_sha256': {}}
        self.write_public()

    def write_public(self):
        for split, rows in self.rows.items():
            path = self.data / f'{split}.encoded.jsonl.gz'
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n')
            self.source['artifacts_sha256'][path.name] = sha256(path)
        (self.data / 'run.json').write_text(json.dumps(self.source), encoding='utf-8')

    def test_exact_physical_roundtrip_and_explicit_relocation(self):
        result = materialize_sft_data(self.data, self.root / 'rebuilt')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['tokenized_binding']['files_sha256'], self.source['tokenized_sha256'])
        self.assertTrue(result['source_unchanged'] and result['implementation_unchanged'])
        restored = load_from_disk(result['tokenized_binding']['directory'])
        self.assertEqual(list(restored['train']), self.rows['train'])
        self.assertEqual(restored['train'].column_names, list(COLUMNS))
        with self.assertRaises(ValueError): resolve_tokenized_directory(self.source)
        selected, binding = resolve_tokenized_directory(self.source, self.root / 'rebuilt/tokenized')
        self.assertEqual(str(selected), binding['directory'])

    def test_corrupt_gzip_is_rejected_before_serialization(self):
        with (self.data / 'train.encoded.jsonl.gz').open('ab') as stream: stream.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'gzip differs'):
            materialize_sft_data(self.data, self.root / 'corrupt')
        self.assertFalse((self.root / 'corrupt/tokenized').exists())
        self.assertEqual(json.loads((self.root / 'corrupt/run.json').read_text())['status'], 'failed')

    def test_reordered_rows_are_not_repaired_or_relabelled_as_same_bytes(self):
        self.rows['train'].reverse(); self.write_public()
        with self.assertRaisesRegex(ValueError, 'physical SHA changed'):
            materialize_sft_data(self.data, self.root / 'reordered')
        self.assertEqual(list(load_from_disk(str(self.root / 'reordered/tokenized'))['train']), self.rows['train'])

    def test_changed_supervision_remains_changed_and_fails_old_physical_sha(self):
        self.rows['train'][0]['labels'][1] = -100; self.write_public()
        with self.assertRaisesRegex(ValueError, 'physical SHA changed'):
            materialize_sft_data(self.data, self.root / 'labels')

    def test_extra_or_changed_arrow_file_is_rejected(self):
        materialize_sft_data(self.data, self.root / 'rebuilt')
        folder = self.root / 'rebuilt/tokenized'
        (folder / 'unexpected.txt').write_text('extra')
        with self.assertRaises(ValueError): verify_tokenized_directory(self.source, folder)
        (folder / 'unexpected.txt').unlink()
        with (folder / 'train/data-00000-of-00001.arrow').open('ab') as stream: stream.write(b'changed')
        with self.assertRaises(ValueError): verify_tokenized_directory(self.source, folder)

    def test_versions_paths_and_existing_outputs_fail_closed(self):
        with patch('agentposttrain.portable_sft_data.importlib.metadata.version', return_value='different'):
            with self.assertRaises(ValueError): serialization_versions(self.source)
        bad = deepcopy(self.source); bad['tokenized_sha256'] = {'../outside': 'a'*64}
        with self.assertRaises(ValueError): validate_source(bad)
        with self.assertRaises(ValueError): materialize_sft_data(self.data, self.data / 'nested-output')
        existing = self.root / 'existing'; existing.mkdir(); (existing / 'keep').write_text('preserve')
        with self.assertRaises(FileExistsError): materialize_sft_data(self.data, existing)
        self.assertEqual((existing / 'keep').read_text(), 'preserve')

    def test_new_profile_keeps_exact_config_path_and_manifest_binding(self):
        materialize_sft_data(self.data, self.root / 'rebuilt')
        directory, binding = resolve_tokenized_directory(self.source, self.root / 'rebuilt/tokenized')
        config = {'tokenized_path': str(directory), 'lora_rank': 32, 'gradient_accumulation_steps': 8}
        profile = {'profile_contract': SFT_PROFILE_CONTRACT, 'config': config, 'tokenized_binding': binding}
        verify_profile_dataset_binding(profile, config, binding)
        mutations = [lambda p: p.update(profile_contract='lf-sft-resource-v2'),
                     lambda p: p['config'].update(tokenized_path='other-machine-path'),
                     lambda p: p['config'].update(gradient_accumulation_steps=4),
                     lambda p: p['tokenized_binding']['files_sha256'].update({'dataset_dict.json': 'f'*64})]
        for change in mutations:
            bad = deepcopy(profile); change(bad)
            with self.assertRaises(ValueError): verify_profile_dataset_binding(bad, config, binding)


if __name__ == '__main__': unittest.main(verbosity=2)
