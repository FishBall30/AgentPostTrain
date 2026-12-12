"""Fixed post-selection four-policy 200/24/12 evaluations plus five frameworks.

Scheduling helper only. It cannot run before the exact DPO validation selection
and predeclared eight-step GRPO complete. It never selects a model from test.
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
folder = root / 'reports/runs/completion-final-evaluation-chain-v1'
folder.mkdir(exist_ok=False)
identity = source_identity(root)
record = {'status': 'running', 'started_at': now(), **identity, 'steps': [],
          'scope': 'post-selection fixed base/SFT/DPO/GRPO; separate all200 test, all24 general anchors, all12 no-tool holdout',
          'matrix_sha256': sha256(root / 'data/manifests/completion_experiment_matrix.json'),
          'test_based_tuning_allowed': False}
write_json(folder / 'run.json', record)
(folder / 'final_evaluation_chain.py').write_bytes(Path(__file__).read_bytes())


def completed(path):
    value = json.loads(Path(path).read_text(encoding='utf8'))
    if value.get('status') != 'completed' or value.get('exit_code') != 0 or not value.get('source_unchanged'):
        raise ValueError('actual source-stable completed stage required: ' + str(path))
    return value


def service(operation, output, run_path, args):
    if not verify_source(root, identity['source_manifest']):
        raise ValueError('production source changed before scheduled evaluation')
    command = [python, '-X', 'utf8', 'scripts/record_completion_vllm.py', '--output', output,
               '--server-python', '../portfolio_delivery/vllm_local/runtime/python.exe',
               '--server-script', '../portfolio_delivery/vllm_local/serve_raw.py', '--operation', operation,
               '--enable-prefix-caching', '--timeout', '21600', '--allow-dirty']
    if run_path is not None:
        model = completed(run_path)
        command += ['--adapter', model['adapter_directory']]
    if operation == 'sample':
        command += ['--split', 'test', '--limit', '200', '--temperature', '0']
    else:
        extra = list(args)
        if run_path is not None:
            extra += ['--adapter-run', str(run_path)]
        command += ['--', *extra]
    step = {'operation': operation, 'command': command, 'output': output, 'status': 'running', 'started_at': now()}
    record['steps'].append(step); write_json(folder / 'run.json', record)
    print(json.dumps({'starting': output}), flush=True)
    code = subprocess.call(command, cwd=root)
    step.update(status='completed' if code == 0 else 'failed', exit_code=code, finished_at=now())
    write_json(folder / 'run.json', record)
    if code:
        raise RuntimeError('real evaluation failure retained; remaining frozen evaluations not launched')
    completed(root / output / 'run.json')
    step['child_run_sha256'] = sha256(root / output / 'run.json')
    write_json(folder / 'run.json', record)


try:
    sft_selection = completed(root / 'reports/runs/completion-sft-selection-v1/run.json')
    dpo_selection_path = root / 'reports/runs/completion-dpo-selection-v1/run.json'
    dpo_selection = completed(dpo_selection_path)
    if sft_selection['stage'] != 'sft' or dpo_selection['stage'] != 'dpo':
        raise ValueError('frozen validation-only SFT and DPO selection required')
    sft = Path(sft_selection['selected_training_run']); dpo = Path(dpo_selection['selected_training_run'])
    grpo = root / 'reports/runs/completion-grpo-eight-steps-v1/run.json'
    grpo_run = completed(grpo)
    for selection, path in ((sft_selection, sft), (dpo_selection, dpo)):
        if selection['selected_training_run_sha256'] != sha256(path):
            raise ValueError('selected model record changed')
    if completed(dpo)['sft_run_sha256'] != sha256(sft) or grpo_run['sft_run_sha256'] != sha256(sft):
        raise ValueError('DPO/GRPO must share the exact selected SFT')
    record['selection_run_sha256'] = sha256(dpo_selection_path)
    record['model_runs'] = {name: str(path) if path else None for name, path in
                            [('base', None), ('sft', sft), ('dpo', dpo), ('grpo', grpo)]}
    write_json(folder / 'run.json', record)
    for name, path in [('base', None), ('sft', sft), ('dpo', dpo), ('grpo', grpo)]:
        service('sample', f'reports/runs/completion-final-{name}-test-v1', path, [])
        service('anchors', f'reports/runs/completion-final-{name}-anchors-v1', path, [])
        service('no_tool', f'reports/runs/completion-final-{name}-no-tool-v1', path,
                ['--mode', 'diagnostic', '--split', 'test', '--selection-record', str(dpo_selection_path)])
    service('planner', 'reports/runs/completion-five-frameworks-v1', dpo, ['--split', 'validation', '--limit', '26'])
    record.update(status='completed', exit_code=0)
except Exception as exc:
    record.update(status='failed', exit_code=1, error_type=type(exc).__name__, error=str(exc))
record.update(finished_at=now(), source_unchanged=verify_source(root, identity['source_manifest']))
if not record['source_unchanged']:
    record.update(status='failed', exit_code=1, source_error='source changed during actual evaluation chain')
write_json(folder / 'run.json', record)
print(json.dumps({'status': record['status'], 'record': str(folder / 'run.json')}), flush=True)
raise SystemExit(record['exit_code'])
