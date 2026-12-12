"""Package the exact completed, selected and evaluated DPO adapter; no upload."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/release/completion-qwen7b-dpo-v1'
TAG = 'completion-qwen7b-dpo-v1'
inputs = {}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    value = json.loads(path.read_text(encoding='utf8'))
    inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    return value


def complete(value):
    if value.get('status') != 'completed' or value.get('exit_code') != 0 or value.get('source_unchanged') is not True:
        raise ValueError('actual complete source-stable experiment required')


complete(read('reports/runs/completion-agent-final-gpu-chain-v1/run.json'))
selection = read('reports/runs/completion-dpo-selection-v1/run.json')
complete(selection)
if selection['stage'] != 'dpo' or selection.get('test_or_anchor_selection') is not False:
    raise ValueError('validation-only DPO selection required')
training_path = Path(selection['selected_training_run'])
if sha(training_path) != selection['selected_training_run_sha256']:
    raise ValueError('selected training record changed')
trained = read(training_path)
complete(trained)
if not trained['training_performed'] or not trained['selected_export_matches_best_tensors']:
    raise ValueError('actual selected/exported DPO weights required')
if trained['reference_before'] != trained['reference_after'] or trained['policy_before'] == trained['policy_after']:
    raise ValueError('reference or actual update evidence differs')
expected = selection['selected_adapter_files_sha256']
if expected != trained['checkpoint_files_sha256']:
    raise ValueError('selection and training adapter manifests differ')
if set(expected) != {'adapter_config.json', 'adapter_model.safetensors'}:
    raise ValueError('review unexpected adapter payload before packaging')
adapter = Path(trained['adapter_directory'])
for name, digest in expected.items():
    if sha(adapter / name) != digest:
        raise ValueError('selected adapter bytes changed')
test = read('reports/runs/completion-final-dpo-test-v1/sampling/run.json')
complete(test)
if test['task_count'] != 200 or test['model']['adapter_files_sha256'] != expected:
    raise ValueError('the exact adapter must have all 200 final test attempts')
results = read('reports/completion_results.json')
if results['final_models']['dpo']['model']['adapter_files_sha256'] != expected:
    raise ValueError('assembled final evaluation adapter identity differs')
model = read('data/manifests/completion_qwen7b.json')
license_path = ROOT / 'artifacts/models/qwen7b/LICENSE'
license_entry = next(e for e in model['files'] if e['path'] == 'LICENSE')
if sha(license_path) != license_entry['sha256'] or model['license'] != 'apache-2.0':
    raise ValueError('actual pinned upstream license required')
OUT.mkdir(parents=True, exist_ok=False)
for name in expected:
    shutil.copyfile(adapter / name, OUT / name)
shutil.copyfile(license_path, OUT / 'LICENSE')
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
provenance = {
    'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
    'repository': 'https://github.com/FishBall30/AgentPostTrain', 'release_tag': TAG,
    'packaging_observed_commit': commit, 'base_model': model['model_id'],
    'base_revision': model['revision'], 'base_manifest_sha256': sha(ROOT / 'data/manifests/completion_qwen7b.json'),
    'license': model['license'], 'license_sha256': license_entry['sha256'],
    'adapter_files_sha256': expected,
    'selected_training_run': training_path.relative_to(ROOT).as_posix(),
    'selected_training_run_sha256': selection['selected_training_run_sha256'],
    'selected_beta': trained['beta'],
    'inputs_sha256': inputs,
    'scope': 'Unmodified adapter config and weights only, original upstream Apache license and model card; no base weights, optimizer, credentials or runtime.',
    'historical_paths': 'Original adapter_config base_model_name_or_path may name the original local directory. Load the separately verified base explicitly; these evaluated config bytes were not rewritten.',
}
(OUT / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
score = results['final_models']['dpo']['primary']['overall']['strict_pass_at_1']
card = f'''---
license: apache-2.0
base_model: Qwen/Qwen2.5-7B-Instruct
library_name: peft
language:
- zh
tags:
- lora
- dpo
- synthetic-data
---

# AgentPostTrain selected DPO adapter

This is the exact two-file adapter selected by all 100 frozen validation tasks and evaluated on all 200 primary test tasks in the linked repository. It is a small local learning experiment in a synthetic stateful tool sandbox, not a production transaction or general safety model.

- Base: `{model['model_id']}`, revision `{model['revision']}`; base weights are distributed separately by the upstream author.
- Selected beta: `{trained['beta']}`; the model starts from the validation-selected rank16 / lr1e-4 SFT adapter.
- Actual SFT: 24 encoded training rows from 19 business episodes plus 4 original general rows; 4/24 rows but 142/2992 supervised tokens are general dialogue.
- Actual DPO: 22 training pairs from 14 tasks and 6 validation pairs from 4 tasks, two epochs and 12 optimizer updates per beta.
- Final primary strict Pass@1: {score['numerator']}/{score['denominator']}. See the complete four-model comparison, separate 24 anchors and 12 no-tool tasks in `reports/completion_results.json`.
- The local teacher and Judge share a model family. Model judgment is not human ground truth, and cleaned acceptance rate is not test success.
- NF4 frozen base / BF16 computation / LoRA training. Precision layout and Windows community vLLM are documented; this is not unquantized full-parameter training or official Linux vLLM validation.

## Load the verified base explicitly

Install the pinned training or serving environment described in the repository. Verify every file in `provenance.json`, load the separately downloaded and manifest-verified base model directory, then load this adapter directory with PEFT or the repository's explicit LoRARequest serving path. Do not rely on the historic absolute path inside the unchanged adapter config.

Original raw requests, outputs, failed/partial resource attempts, selected checkpoint evidence, licenses and reproducible commands are in the public repository. These adapters do not include base weights, tokenizer, optimizer, or training runtime. No assertion is made about unseen tools, genuine customer accounts, online business lift, broad safety, or the user's personal interview proficiency.
'''
(OUT / 'README.md').write_text(card, encoding='utf8')
members = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(OUT.iterdir()) if p.is_file()}
(OUT / 'SHA256SUMS.json').write_text(json.dumps(members, indent=2) + '\n', encoding='utf8')
archive = OUT.parent / (TAG + '.zip')
if archive.exists():
    raise ValueError('preserve existing release archive')
with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as package:
    for path in sorted(OUT.iterdir()):
        package.write(path, arcname=path.name)
with zipfile.ZipFile(archive) as package:
    expected_members = set(members) | {'SHA256SUMS.json'}
    if set(package.namelist()) != expected_members:
        raise ValueError('unexpected release archive payload')
    for name in expected_members:
        if hashlib.sha256(package.read(name)).hexdigest() != sha(OUT / name):
            raise ValueError('archive bytes differ')
receipt = {'status': 'packaged_not_uploaded', 'release_tag': TAG, 'archive': str(archive),
           'archive_sha256': sha(archive), 'archive_bytes': archive.stat().st_size,
           'adapter_files_sha256': expected, 'package_members': members,
           'packaging_script_sha256': sha(Path(__file__)), 'inputs_sha256': inputs}
(OUT.parent / (TAG + '.packaging.json')).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
print(json.dumps(receipt, indent=2))
