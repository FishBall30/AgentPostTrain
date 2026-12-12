"""Read-only stdlib schema checks; synthetic future records are not experiment results."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
HELPER = REPO / 'artifacts/completion-detached-launches/assemble_agent_results.py'
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def main():
    raw = HELPER.read_bytes()
    (OUT / 'assemble_agent_results.reviewed.py').write_bytes(raw)
    paths = {'clean': 'reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution/run.json',
             'sft': 'reports/runs/completion-sft-selection-v1/run.json',
             'prefs': 'reports/runs/completion-preferences-n4-v1/completion-preferences-n4-v1-execution/run.json'}
    fields = {
        'clean': ['candidate_coverage','funnel','encoded_variant_rows','encoded_unique_candidate_episodes','train_examples','validation_examples','general_examples','general_conversation_fraction','general_supervised_token_fraction','general_unique_user_prompts','descriptive_cross_comparison'],
        'sft': ['selected_index','selected_training_run_sha256','selected_adapter_files_sha256','candidates','rule'],
        'prefs': ['task_count','samples_per_task','temperature','actual_rollouts','group_outcomes','eligible_pairs','sft_run_sha256']}
    loaded = {name: json.loads((REPO / path).read_bytes()) for name, path in paths.items()}
    actual = {name: {'path': path, 'sha256': sha((REPO / path).read_bytes()),
                     'missing_requested_fields': [k for k in fields[name] if k not in loaded[name]],
                     'status': loaded[name]['status']} for name, path in paths.items()}
    fixtures = {path: value for name, path in paths.items() for value in [loaded[name]]}
    common = {'status': 'completed', 'source_unchanged': True, 'exit_code': 0}
    fixtures['reports/runs/completion-agent-final-gpu-chain-v1/run.json'] = dict(common)
    arm_fields = ['optimizer_updates','selected_validation_loss','input_counts','peak_allocated_bytes','peak_reserved_bytes']
    actual['sft_arms'] = []
    for candidate in loaded['sft']['candidates']:
        path = Path(candidate['training_run']); row = json.loads(path.read_bytes())
        fixtures[path.relative_to(REPO).as_posix()] = row
        actual['sft_arms'].append({'path': path.relative_to(REPO).as_posix(), 'sha256': sha(path.read_bytes()),
                                  'missing_requested_fields': [k for k in arm_fields if k not in row],
                                  'matches_candidate_sha256': sha(path.read_bytes()) == candidate['run_sha256']})
    weights = {'adapter_config.json': 'a'*64, 'adapter_model.safetensors': 'b'*64}
    dpo = {**common, 'selected_index': 0, 'selected_training_run_sha256': 'c'*64,
           'selected_adapter_files_sha256': weights, 'validation_rollouts': [], 'rule': 'synthetic schema fixture', 'candidates': []}
    for index, beta in enumerate((.1, .3)):
        path = REPO / f'artifacts/completion-result-assembly-review/synthetic-dpo-{index}.json'
        dpo['candidates'].append({'training_run': str(path), 'run_sha256': 'd'*64})
        fixtures[path.relative_to(REPO).as_posix()] = {**common, 'optimizer_updates': 12, 'selected_validation_loss': .5,
            'input_counts': {'train': 22, 'validation': 6}, 'peak_allocated_bytes': 1, 'peak_reserved_bytes': 1,
            'training_config': {}, 'beta': beta}
    fixtures['reports/runs/completion-dpo-selection-v1/run.json'] = dpo
    fixtures['reports/runs/completion-grpo-eight-steps-v1/run.json'] = {**common,
        'optimizer_updates': 8, 'sampled_actions': 32, 'group_count': 8, 'homogeneous_groups': 0,
        'parameters_changed': True, 'sft_run_sha256': 'e'*64, 'selection': 'synthetic schema fixture',
        'peak_allocated_bytes': 1, 'peak_reserved_bytes': 1}
    def metric(denominator):
        return {'numerator': 0, 'denominator': denominator, 'value': 0.0}
    for name in ('base', 'sft', 'dpo', 'grpo'):
        prefix = f'reports/runs/completion-final-{name}'
        fixtures[prefix+'-test-v1/sampling/run.json'] = {**common, 'task_count': 200, 'code_commit': 'synthetic',
            'task_manifest_sha256': 'f'*64, 'config': {'split': 'test'},
            'model': {'adapter_files_sha256': {} if name == 'base' else weights}}
        fixtures[prefix+'-test-v1/sampling/summary.json'] = {'overall': {'episodes': 200, 'strict_pass_at_1': metric(200)}}
        fixtures[prefix+f'-anchors-v1/completion-final-{name}-anchors-v1-execution/run.json'] = {**common,
            'count': 24, 'accuracy': metric(24), 'format_rate': metric(24),
            'by_category': {str(i): metric(6) for i in range(4)}}
        fixtures[prefix+f'-no-tool-v1/completion-final-{name}-no-tool-v1-execution/run.json'] = {**common,
            'summary': {'strict_success': metric(12)}}
    fixtures['reports/runs/completion-five-frameworks-v1/completion-five-frameworks-v1-execution/run.json'] = {
        **common, 'tasks_per_arm': 26, 'split': 'validation', 'retrieval': {}, 'task_manifest_sha256': 'f'*64,
        'arms': {name: {'strict_pass_at_1': metric(26)} for name in ('react_full','plan_full','plan_window','plan_summary','plan_summary_bge')}}
    throughput_key = 'reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json'
    fixtures[throughput_key] = {'status': 'completed', 'source_unchanged': True, 'adapter_sha256': weights,
        'startup_seconds': 1., 'prefix_caching': False, 'quantization': 'bitsandbytes', 'dtype': 'bfloat16',
        'environment': {}, 'request_evidence_counts': {'requests_started': 33, 'raw_http_responses': 33, 'terminal_receipts': 33},
        'responses': [{'concurrency': c, 'requests': 16, 'raw_responses': [{}]*16} for c in (1,4)]}
    # Execute only the original assembly expressions, using in-memory JSON and
    # suppressing its final output write. Never import/execute any chain or model.
    tree = ast.parse(raw, filename=str(HELPER))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'out' for t in node.targets):
            break
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('ROOT','inputs') for t in node.targets):
            continue
        if isinstance(node, ast.FunctionDef) and node.name == 'read':
            continue
        nodes.append(node)
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(HELPER), 'exec')
    def execute(mapping):
        inputs = {}
        def read(path, completed=False):
            path = Path(path); key = path.relative_to(REPO).as_posix() if path.is_absolute() else path.as_posix()
            value = deepcopy(mapping[key]); inputs[key] = sha(json.dumps(value, sort_keys=True).encode())
            if completed and (value.get('status') != 'completed' or not value.get('source_unchanged') or value.get('exit_code', 0) != 0):
                raise ValueError('completed artifact required')
            return value
        env = {'ROOT': REPO, 'inputs': inputs, 'read': read}
        try:
            exec(code, env)
            return {'accepted': True, 'model_count': len(env['result']['final_models'])}
        except Exception as exc:
            return {'accepted': False, 'error_type': type(exc).__name__, 'error': str(exc)}
    tests = {'schema_positive': execute(fixtures)}
    changes = {
        'primary_metric_denominator_199': lambda f: f['reports/runs/completion-final-base-test-v1/sampling/summary.json']['overall']['strict_pass_at_1'].update(denominator=199),
        'anchors_metric_denominator_23': lambda f: f['reports/runs/completion-final-base-anchors-v1/completion-final-base-anchors-v1-execution/run.json']['accuracy'].update(denominator=23),
        'primary_model_adapter_mismatch': lambda f: f['reports/runs/completion-final-dpo-test-v1/sampling/run.json']['model'].update(adapter_files_sha256={}),
        'primary_task_identity_mismatch': lambda f: f['reports/runs/completion-final-sft-test-v1/sampling/run.json'].update(task_manifest_sha256='0'*64),
        'throughput_no_responses': lambda f: f[throughput_key].update(responses=[], request_evidence_counts={}),
        'existing_candidate_bound_sha_mismatch': lambda f: f[loaded['sft']['candidates'][0]['training_run'].replace('\\','/').removeprefix(REPO.as_posix()+'/')].update(selected_validation_loss=999.)}
    for name, change in changes.items():
        altered = deepcopy(fixtures); change(altered); tests[name] = execute(altered)
    record = {'scope': 'Read-only existing-record schema check plus in-memory synthetic future schema controls. No final assembly output, chains, tokenizer, model, torch or GPU executed. Accepted mutations expose absent assembly checks; they are not observed corruption of real results.',
              'helper_sha256': sha(raw), 'helper_unchanged': sha(HELPER.read_bytes()) == sha(raw),
              'existing_records': actual, 'synthetic_controls': tests}
    (OUT/'schema_controls.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'helper_unchanged': record['helper_unchanged'], 'controls': tests}))


if __name__ == '__main__': main()
