"""Rebuild frozen SFT Arrow bytes from public encoded rows; never retokenize."""
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import re
from datetime import datetime, timezone

from .model_assets import sha256

SFT_PROFILE_CONTRACT = 'lf-sft-resource-v3'
MATERIALIZATION_CONTRACT = 'public-sft-arrow-reconstruction-v1'
COLUMNS = ('input_ids', 'attention_mask', 'labels')
SPLITS = ('train', 'validation')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def validate_source(source):
    if (source.get('status') != 'completed' or type(source.get('exit_code')) is not int
            or source['exit_code'] != 0 or source.get('source_unchanged') is not True):
        raise ValueError('completed source-stable clean run required')
    if not isinstance(source.get('tokenized_sha256'), dict) or not source['tokenized_sha256']:
        raise ValueError('original physical tokenized manifest required')
    for name, value in source['tokenized_sha256'].items():
        if type(name) is not str or type(value) is not str:
            raise ValueError('physical tokenized manifest names and SHA must be strings')
        path = PurePosixPath(name)
        if (path.is_absolute() or path.as_posix() != name
                or '\\' in name or ':' in name or any(part in ('', '.', '..') for part in path.parts)
                or re.fullmatch('[0-9a-f]{64}', str(value)) is None):
            raise ValueError('invalid relative physical tokenized manifest')


def serialization_versions(source):
    expected = source.get('packages', {})
    actual = {name: importlib.metadata.version(name) for name in ('datasets', 'pyarrow')}
    if expected.get('datasets') != '4.0.0' or actual['datasets'] != '4.0.0':
        raise ValueError('datasets 4.0.0 is required for this physical reconstruction contract')
    if not expected.get('pyarrow') or actual['pyarrow'] != expected['pyarrow']:
        raise ValueError('pyarrow version differs from original clean run')
    return actual


def verify_tokenized_directory(source, directory):
    """Accept relocation only after every original file and exact file set match."""
    validate_source(source)
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError('tokenized directory missing; materialize public encoded gzip first')
    actual = {}
    for path in directory.rglob('*'):
        if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
            raise ValueError('linked tokenized artifacts are outside the frozen file contract')
        if path.is_file():
            actual[path.relative_to(directory).as_posix()] = sha256(path)
    if actual != source['tokenized_sha256']:
        raise ValueError('tokenized file set or original physical SHA changed')
    return {'contract': MATERIALIZATION_CONTRACT, 'directory': str(directory),
            'files_sha256': actual, 'physical_bytes_equal_to_clean_run': True}


def resolve_tokenized_directory(source, override=None):
    validate_source(source)
    serialization_versions(source)
    selected = override if override is not None else source.get('tokenized_path')
    if not selected:
        raise ValueError('tokenized directory must be supplied')
    directory = Path(selected).resolve()
    return directory, verify_tokenized_directory(source, directory)


def verify_profile_dataset_binding(profile, expected_config, tokenized_binding):
    """Do not strip data paths or other configuration fields when relocating."""
    if profile.get('profile_contract') != SFT_PROFILE_CONTRACT:
        raise ValueError('fresh portable-data SFT resource profile required; old profile cannot authorize new source')
    if profile.get('config') != expected_config:
        raise ValueError('profile did not use the actual frozen LF memory configuration')
    if profile.get('tokenized_binding') != tokenized_binding:
        raise ValueError('profile tokenized path or physical identity differs')


def _read_encoded(path):
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                raise ValueError('blank encoded row is not silently discarded')
            row = json.loads(line)
            if type(row) is not dict or set(row) != set(COLUMNS):
                raise ValueError('exact three frozen token columns required')
            ids, mask, labels = (row[key] for key in COLUMNS)
            if (type(ids) is not list or not 1 < len(ids) <= 4096
                    or any(type(x) is not int or x < 0 for x in ids)
                    or type(mask) is not list or len(mask) != len(ids)
                    or any(type(x) is not int or x != 1 for x in mask)
                    or type(labels) is not list or len(labels) != len(ids)
                    or any(type(label) is not int or label not in (-100, token) for label, token in zip(labels, ids))
                    or not any(x != -100 for x in labels[1:])):
                raise ValueError('invalid frozen unpadded token arrays or supervision')
            # clean_completion.py builds these columns in this order before
            # save_to_disk. Public JSONL sorts its keys, so restore column order.
            rows.append({key: row[key] for key in COLUMNS})
    return rows


def materialize_sft_data(data_run, output):
    """Create output/tokenized plus a separate run record; never overwrite."""
    data_run, output = Path(data_run).resolve(), Path(output).resolve()
    if output == data_run or output.is_relative_to(data_run):
        raise ValueError('output must be outside the immutable source run')
    output.mkdir(parents=True, exist_ok=False)
    implementation = {str(path): sha256(path) for path in (Path(__file__), Path(__file__).with_name('model_assets.py'))}
    record = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
              'contract': MATERIALIZATION_CONTRACT, 'data_run': str(data_run),
              'implementation_sha256': implementation,
              'scope': 'CPU serialization of public encoded rows; no tokenizer, model, GPU or original Arrow input'}
    _write(output / 'run.json', record)
    bindings = {}
    try:
        run_path = data_run / 'run.json'
        bindings[str(run_path)] = sha256(run_path)
        source = json.loads(run_path.read_text(encoding='utf-8'))
        validate_source(source)
        record['packages'] = serialization_versions(source)
        rows = {}
        for split in SPLITS:
            path = data_run / f'{split}.encoded.jsonl.gz'
            expected = source.get('artifacts_sha256', {}).get(path.name)
            if not expected or sha256(path) != expected:
                raise ValueError('public encoded gzip differs from original clean artifact SHA')
            bindings[str(path)] = expected
            rows[split] = _read_encoded(path)
            if type(source.get(f'{split}_examples')) is not int or len(rows[split]) != source[f'{split}_examples'] or not rows[split]:
                raise ValueError('encoded row count differs from completed clean run')
        record.update(input_sha256=bindings, row_counts={s: len(rows[s]) for s in SPLITS},
                      logical_rows_sha256={s: _digest(rows[s]) for s in SPLITS},
                      ordered_row_sha256={s: [_digest(r) for r in rows[s]] for s in SPLITS},
                      column_order=list(COLUMNS))
        _write(output / 'run.json', record)
        from datasets import Dataset, DatasetDict, load_from_disk
        tokenized = output / 'tokenized'
        DatasetDict({s: Dataset.from_list(rows[s]) for s in SPLITS}).save_to_disk(str(tokenized))
        restored = load_from_disk(str(tokenized))
        if (list(restored) != list(SPLITS) or any(restored[s].column_names != list(COLUMNS)
                or list(restored[s]) != rows[s] for s in SPLITS)):
            raise ValueError('restored logical row order, arrays, or columns differ')
        binding = verify_tokenized_directory(source, tokenized)
        if any(sha256(Path(path)) != value for path, value in bindings.items()):
            raise ValueError('public source changed during reconstruction')
        if any(sha256(Path(path)) != value for path, value in implementation.items()):
            raise ValueError('materializer source changed during reconstruction')
        record.update(status='completed', exit_code=0, source_unchanged=True,
                      implementation_unchanged=True, logical_rows_and_order_equal=True, tokenized_binding=binding)
    except Exception as exc:
        record.update(status='failed', exit_code=1, error_type=type(exc).__name__, error=str(exc))
        record['finished_at'] = datetime.now(timezone.utc).isoformat()
        _write(output / 'run.json', record)
        raise
    record['finished_at'] = datetime.now(timezone.utc).isoformat()
    _write(output / 'run.json', record)
    return record
