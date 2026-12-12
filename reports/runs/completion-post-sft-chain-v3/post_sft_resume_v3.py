"""Execute the predeclared preference/DPO/validation/GRPO stages sequentially.

Prepared scheduling helper, not evidence of execution. No retry, task selection,
or success filtering. Every process uses the production evidence recorders.
"""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'src'))
from agentposttrain.completion_evidence import source_identity, verify_source, write_json, now
from agentposttrain.model_assets import sha256

python = str(root / 'artifacts/environments/completion-py313-training/Scripts/python.exe')
folder = root / 'reports/runs/completion-post-sft-chain-v3'
folder.mkdir(exist_ok=False)
identity = source_identity(root)
record = {'status': 'running', 'started_at': now(), **identity, 'steps': [],
          'scope': 'Reuse exact completed 364-rollout preference evidence after preserved resource failure; new allocator v4 profile, two-beta two-epoch LF DPO, all100 validation, selected DPO, eight-step GRPO',
          'matrix_sha256': sha256(root / 'data/manifests/completion_experiment_matrix.json')}
write_json(folder / 'run.json', record)
(folder / 'post_sft_resume_v3.py').write_bytes(Path(__file__).read_bytes())


def completed(path):
    value = json.loads(Path(path).read_text(encoding='utf8'))
    if value.get('status') != 'completed' or value.get('exit_code') != 0 or not value.get('source_unchanged'):
        raise ValueError('actual source-stable completed stage required: ' + str(path))
    return value


def execute(command, output):
    if not verify_source(root, identity['source_manifest']):
        raise ValueError('production source changed before scheduled stage')
    step = {'command': command, 'output': output, 'status': 'running', 'started_at': now()}
    record['steps'].append(step); write_json(folder / 'run.json', record)
    print(json.dumps({'starting': output}), flush=True)
    code = subprocess.call(command, cwd=root)
    step.update(status='completed' if code == 0 else 'failed', exit_code=code, finished_at=now())
    write_json(folder / 'run.json', record)
    if code:
        raise RuntimeError('real child failure retained; later stages not launched')
    result = completed(root / output / 'run.json')
    step['child_run_sha256'] = sha256(root / output / 'run.json')
    write_json(folder / 'run.json', record)
    return result


def job(script, output, args, timeout=14400):
    return execute([python, '-X', 'utf8', 'scripts/record_completion_job.py', '--script', script,
                    '--output', output, '--timeout', str(timeout), '--allow-dirty', '--', *args], output)


def service(operation, output, adapter, args, timeout=14400):
    command = [python, '-X', 'utf8', 'scripts/record_completion_vllm.py', '--output', output,
               '--server-python', '../portfolio_delivery/vllm_local/runtime/python.exe',
               '--server-script', '../portfolio_delivery/vllm_local/serve_raw.py', '--operation', operation,
               '--enable-prefix-caching', '--timeout', str(timeout), '--allow-dirty', '--adapter', str(adapter)]
    if operation == 'sample':
        command += ['--split', 'validation', '--limit', '100', '--temperature', '0']
    else:
        command += ['--', *args]
    return execute(command, output)


try:
    selected = completed(root / 'reports/runs/completion-sft-selection-v1/run.json')
    if selected['stage'] != 'sft':
        raise ValueError('frozen SFT grid selection required')
    sft = Path(selected['selected_training_run'])
    if sha256(sft) != selected['selected_training_run_sha256']:
        raise ValueError('selected SFT changed')
    sft_run = completed(sft)
    record['selected_sft_run'] = str(sft)
    record['selected_sft_run_sha256'] = sha256(sft)
    prefs_outer = 'reports/runs/completion-preferences-n4-v1'
    prefs = prefs_outer + '/completion-preferences-n4-v1-execution'
    completed(root / prefs_outer / 'run.json')
    prior = completed(root / prefs / 'run.json')
    if prior['sft_run_sha256'] != sha256(sft) or prior['actual_rollouts'] != 364:
        raise ValueError('completed original on-policy evidence identity differs')
    if prior['group_outcomes']['train']['encoded_pairs'] != 22 or prior['group_outcomes']['validation']['encoded_pairs'] != 6:
        raise ValueError('unchanged actual preference pair counts required')
    record['reused_preferences']={'run':prefs+'/run.json','sha256':sha256(root/prefs/'run.json'),
        'evidence_commit':'47242175c67121fbdcfa6dde1b3a398acc59f3d8','resampled':False}
    write_json(folder/'run.json',record)
    if not prior.get('training_ready'):
        raise ValueError('actual preference train/validation pair set empty; cannot invent negatives')
    profile = 'reports/runs/completion-dpo-profile-v3'
    common = ['--sft-run', str(sft), '--preferences', prefs, '--epochs', '2']
    job('train_completion_lf_dpo.py', profile, [*common, '--beta', '0.1', '--profile-only'])
    trainings, evaluations = [], []
    for beta in ('0.1', '0.2'):
        name = 'completion-dpo-beta' + beta.replace('.', '') + '-v2'
        output = 'reports/runs/' + name
        trained = job('train_completion_lf_dpo.py', output,
                      [*common, '--beta', beta, '--profile-run', profile + '/run.json'])
        validation = 'reports/runs/' + name + '-validation'
        service('sample', validation, Path(trained['adapter_directory']), [])
        trainings.append(output + '/run.json'); evaluations.append(validation + '/sampling')
    select_args = ['--stage', 'dpo']
    for path in trainings:
        select_args += ['--run', path]
    for path in evaluations:
        select_args += ['--evaluation-run', path]
    job('select_completion_model.py', 'reports/runs/completion-dpo-selection-v1', select_args, timeout=600)
    job('train_completion_grpo.py', 'reports/runs/completion-grpo-eight-steps-v1',
        ['--sft-run', str(sft), '--preferences', prefs, '--steps', '8'], timeout=21600)
    record.update(status='completed', exit_code=0)
except Exception as exc:
    record.update(status='failed', exit_code=1, error_type=type(exc).__name__, error=str(exc))
record.update(finished_at=now(), source_unchanged=verify_source(root, identity['source_manifest']))
if not record['source_unchanged']:
    record.update(status='failed', exit_code=1, source_error='source changed during actual chain')
write_json(folder / 'run.json', record)
print(json.dumps({'status': record['status'], 'record': str(folder / 'run.json')}), flush=True)
raise SystemExit(record['exit_code'])
