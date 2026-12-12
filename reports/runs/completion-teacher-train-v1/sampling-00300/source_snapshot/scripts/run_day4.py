"""Prepare traceable SFT turns with a real tokenizer; no language-model execution."""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from agentposttrain.pipeline import read_jsonl
from agentposttrain.tasks import digest, validate_splits

INPUT_NAMES = {'tasks.private.jsonl', 'accepted_train.jsonl', 'accepted_validation.jsonl',
               'accepted_test.jsonl', 'reference.trajectories.jsonl', 'no_retry.trajectories.jsonl',
               'split_manifest.json', 'run.json'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError('JSON input exceeds 32 MiB')
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result: raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    def constant(value): raise ValueError('nonfinite JSON constant: ' + value)
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=constant)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')


def write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='\n') as out:
        for row in rows: out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def load_config(path):
    value = read_json(path)
    fixed = {'schema_version': 1, 'protocol': 'day4-sft-preparation-v1', 'training_split': 'train',
             'oversize_policy': 'reject_whole_assistant_turn', 'packing': False, 'model_training': False}
    if type(value) is not dict or set(value) != set(fixed) | {'max_length', 'pad_to_multiple_of'}:
        raise ValueError('unknown or missing Day 4 configuration fields')
    if any(type(value[k]) is not type(v) or value[k] != v for k, v in fixed.items()):
        raise ValueError('unsupported training protocol or split')
    for name, low, high in (('max_length', 32, 32768), ('pad_to_multiple_of', 1, 128)):
        if type(value[name]) is not int or not low <= value[name] <= high:
            raise ValueError('invalid ' + name)
    if value['max_length'] % value['pad_to_multiple_of']:
        raise ValueError('max_length must be divisible by the padding multiple')
    return value


def load_inputs(path):
    manifest = read_json(path)
    if (type(manifest) is not dict or set(manifest) != {'schema_version', 'source_run_id',
            'source_code_commit', 'source_evidence_commit', 'data_origin', 'files'}
            or type(manifest['schema_version']) is not int or manifest['schema_version'] != 1
            or manifest['data_origin'] != 'original_synthetic_scripted'
            or type(manifest['files']) is not dict or set(manifest['files']) != INPUT_NAMES):
        raise ValueError('invalid pinned Day 3 input manifest')
    for key in ('source_code_commit', 'source_evidence_commit'):
        if type(manifest[key]) is not str or not re.fullmatch('[0-9a-f]{40}', manifest[key]):
            raise ValueError('invalid source commit identity')
    paths, hashes = {}, {}
    for name, item in manifest['files'].items():
        if type(item) is not dict or set(item) != {'path', 'size_bytes', 'sha256'}:
            raise ValueError('invalid input file entry')
        if (type(item['path']) is not str or Path(item['path']).is_absolute()
                or type(item['size_bytes']) is not int or not 0 < item['size_bytes'] <= 32 * 1024 * 1024
                or type(item['sha256']) is not str or not re.fullmatch('[0-9a-f]{64}', item['sha256'])):
            raise ValueError('invalid input path, bound or hash')
        actual = (ROOT / item['path']).resolve()
        if not actual.is_relative_to(ROOT) or actual.stat().st_size != item['size_bytes'] or sha(actual) != item['sha256']:
            raise ValueError('pinned input is outside repository or differs: ' + name)
        paths[name], hashes[item['path']] = actual, sha(actual)
    previous = read_json(paths['run.json'])
    if (previous.get('run_id') != manifest['source_run_id'] or previous.get('code_commit') != manifest['source_code_commit']
            or previous.get('status') != 'completed' or previous.get('exit_code') != 0
            or previous.get('working_tree_clean') is not True or previous.get('source_unchanged_during_run') is not True):
        raise ValueError('pinned source run does not prove successful clean execution')
    for name in INPUT_NAMES - {'run.json'}:
        if previous['artifacts_sha256'].get(name) != sha(paths[name]):
            raise ValueError('input differs from its producing run: ' + name)
    tasks = read_jsonl(paths['tasks.private.jsonl'])
    validate_splits(tasks)
    split_manifest = read_json(paths['split_manifest.json'])
    fields = ('task_id', 'group_id', 'template_id', 'scenario_family', 'difficulty', 'split')
    if split_manifest['tasks'] != [{k: task[k] for k in fields} for task in tasks]:
        raise ValueError('task and split manifests disagree')
    mapping = {t['task_id']: t for t in tasks}
    candidates = []
    for split in ('train', 'validation', 'test'):
        rows = read_jsonl(paths['accepted_' + split + '.jsonl'])
        if any(row.get('task_id') not in mapping or mapping[row['task_id']]['split'] != split for row in rows):
            raise ValueError('accepted file contains a foreign split')
        candidates.extend(rows)
    return manifest, hashes, tasks, candidates, read_jsonl(paths['reference.trajectories.jsonl']), read_jsonl(paths['no_retry.trajectories.jsonl'])


def run(output, config_path, input_manifest, tokenizer_dir):
    output = Path(output).resolve()
    if output.exists(): raise ValueError('output exists; preserve evidence by choosing a new directory')
    config = load_config(config_path)
    config_hash, manifest_hash = sha(config_path), sha(input_manifest)
    manifest, inputs, tasks, candidates, reference, no_retry = load_inputs(input_manifest)
    from agentposttrain.sft_messages import build_conversations, preference_audit
    from agentposttrain.sft_encoding import encode_conversations, collate_examples, masked_causal_cross_entropy
    from agentposttrain.tokenizer_assets import MODEL_ID, REVISION, load_tokenizer, verify_tokenizer_files
    conversations = build_conversations(tasks, candidates)
    preferences = preference_audit(tasks, reference, no_retry)
    assets_before = verify_tokenizer_files(tokenizer_dir)
    tokenizer = load_tokenizer(tokenizer_dir)
    encoded = encode_conversations(conversations, tokenizer, max_length=config['max_length'], split='train')
    examples = encoded['examples']
    if not examples:
        raise ValueError('no usable train turns; refusing an empty training-ready export')
    if any(row['split'] != 'train' for row in examples): raise ValueError('held-out data reached train output')
    control_parent = next(c for c in conversations if c['split'] == 'train')
    controls = []
    for name, marker, length, expected_reason in (
            ('role_marker', '<|im_start|>', config['max_length'], 'RESERVED_MARKER_IN_MESSAGE'),
            ('non_special_added_token', '<|fim_prefix|>', config['max_length'], 'RESERVED_MARKER_IN_MESSAGE'),
            ('whole_turn_overlength', None, 32, 'MAX_LENGTH_EXCEEDED')):
        altered = deepcopy(control_parent)
        if marker is not None: altered['messages'][1]['content'] += marker
        result = encode_conversations([altered], tokenizer, max_length=length, split='train')
        if result['examples'] or not result['decisions'] or any(d['reason'] != expected_reason for d in result['decisions']):
            raise ValueError('real-tokenizer preprocessing control failed: ' + name)
        controls.append({'name': name, 'source': 'explicit_preprocessing_control_not_a_model_failure',
                         'parent_trajectory_id': control_parent['trajectory_id'], 'expected_reason': expected_reason,
                         'accepted_examples': len(result['examples']), 'decisions': result['decisions']})
    shortest = min(examples, key=lambda e: len(e['input_ids']))
    longest = max(examples, key=lambda e: len(e['input_ids']))
    probe = collate_examples([shortest, longest], tokenizer.pad_token_id,
                            pad_to_multiple_of=config['pad_to_multiple_of'])
    loss = masked_causal_cross_entropy([[0., 0.], [0., 0.], [0., 0.]], [-100, 1, -100])
    changed_ignored_loss = masked_causal_cross_entropy([[0., 0.], [100., -100.], [-100., 100.]], [-100, 1, -100])
    if not math.isclose(loss, math.log(2), rel_tol=0, abs_tol=1e-12) or loss != changed_ignored_loss:
        raise ValueError('analytic causal loss or ignored-position diagnostic failed')
    current = {p: sha(ROOT / p) for p in inputs}
    if (current != inputs or config_hash != sha(config_path) or manifest_hash != sha(input_manifest)
            or verify_tokenizer_files(tokenizer_dir) != assets_before):
        raise ValueError('inputs or tokenizer assets changed during execution')
    output.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'validation', 'test'):
        write_jsonl(output / ('conversations.' + split + '.jsonl'), [c for c in conversations if c['split'] == split])
    write_jsonl(output / 'train.examples.jsonl', examples)
    write_jsonl(output / 'encoding.decisions.jsonl', encoded['decisions'])
    write_jsonl(output / 'preference.decisions.jsonl', preferences['decisions'])
    write_json(output / 'collator_probe.json', {'sample_ids': [e['sample_id'] for e in (shortest, longest)],
               'padding_side': 'right', 'packing': False, 'batch': probe})
    write_json(output / 'loss_diagnostic.json', {'kind': 'analytic_two_class_fixture_not_model_loss',
               'causal_shift': True, 'labels': [-100, 1, -100], 'expected_loss': math.log(2),
               'actual_loss': loss, 'changed_ignored_position_loss': changed_ignored_loss})
    write_json(output / 'tokenizer_controls.json', {'checks': controls, 'passed': True})
    write_json(output / 'review_samples.json', {'human_review_status': 'pending', 'instruction':
        'Inspect real rendered text, token IDs and labels; automatic checks are not human review.',
        'examples': [shortest, longest]})
    report = {'schema_version': 1, 'protocol': config['protocol'], 'source': manifest,
        'input_sha256': inputs, 'input_manifest_sha256': manifest_hash, 'config_sha256': config_hash,
        'input_unchanged_during_run': True, 'data_origin': 'original_synthetic_scripted',
        'tokenizer': {'model_id': MODEL_ID, 'revision': REVISION, 'files': assets_before,
                      'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode('utf-8')).hexdigest(),
                      'class': type(tokenizer).__name__, 'eos_token_id': tokenizer.eos_token_id,
                      'pad_token_id': tokenizer.pad_token_id,
                      'versions': {n: importlib.metadata.version(n) for n in ('transformers', 'tokenizers', 'jinja2')}},
        'conversations_by_split': dict(Counter(c['split'] for c in conversations)),
        'encoding': encoded['summary'], 'preference': preferences['summary'],
        'train_examples': len(examples), 'model_training_performed': False,
        'model_inference_performed': False, 'human_review_status': 'pending',
        'limitations': ['Only fixed tokenizer/chat-template preprocessing was executed; no model weights, SFT or DPO training.',
            'Scripted trajectories are not model-generated samples or independent human labels.',
            'Only train assistant turns are training examples; held-out preference differences cannot become training pairs.',
            'One target assistant turn per sample, no sequence packing; earlier context is visible but loss-masked.',
            'No generic-corpus mixture or forgetting measurement; no model performance or improvement claim.',
            'Toy analytic loss checks masking/causal shift, not a Qwen training loss.']}
    write_json(output / 'summary.json', report)
    return report


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'): stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/day4.json')
    parser.add_argument('--input-manifest', type=Path, default=ROOT / 'data/manifests/day4_inputs.json')
    parser.add_argument('--tokenizer-dir', type=Path, default=ROOT / 'artifacts/tokenizers/qwen2.5-1.5b-instruct')
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.output, args.config, args.input_manifest, args.tokenizer_dir), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f'day4 preparation failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__': raise SystemExit(main())
