"""Assemble completed formal records after checking their existing SHA links.

Stdlib only. This validates recorded identities and denominators, not fresh
model execution or replay of every episode. It never launches a model.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
WEIGHT_NAMES = ('adapter_config.json', 'adapter_model.safetensors')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode())


def server_protocol(server):
    # Same adapter-independent identity normalization as select_completion_model.py.
    return {k:v for k,v in server.items() if k not in ('status','identity_sha256','adapter_files_sha256')}


class Records:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.inputs = {}

    def path(self, path):
        path = Path(path)
        path = (path if path.is_absolute() else self.root / path).resolve()
        require(path.is_relative_to(self.root), 'record path outside repository')
        return path

    def relative(self, path):
        return self.path(path).relative_to(self.root).as_posix()

    def raw(self, path):
        return self.path(path).read_bytes()

    def read(self, path, *, completed=False, expected=None, probe=False):
        raw = self.raw(path)
        key = self.relative(path)
        value_sha = digest_bytes(raw)
        if expected is not None:
            require(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected) is not None
                    and expected == value_sha, 'record SHA mismatch: ' + key)
        require(key not in self.inputs or self.inputs[key] == value_sha, 'record changed during assembly: ' + key)
        self.inputs[key] = value_sha
        value = json.loads(raw)
        if completed:
            require(value.get('status') == 'completed' and value.get('source_unchanged') is True,
                    'completed source-stable artifact required: ' + key)
            # record_probe.py returns its process exit status, but does not
            # serialize an exit_code field. Its master step records that exit.
            require((probe and 'exit_code' not in value) or
                    (type(value.get('exit_code')) is int and value['exit_code'] == 0),
                    'successful recorded exit required: ' + key)
        return value

    def linked(self, path, expected, **kwargs):
        require(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected) is not None,
                'nonempty parent SHA required')
        return self.read(path, expected=expected, **kwargs)

    def sha(self, path):
        return self.inputs[self.relative(path)]

    def unchanged(self):
        return all(digest_bytes(self.raw(path)) == value for path, value in self.inputs.items())


def metric(value, denominator=None):
    n, d, v = (value[k] for k in ('numerator', 'denominator', 'value'))
    require(type(n) is int and type(d) is int and 0 <= n <= d, 'invalid metric counts')
    require(denominator is None or d == denominator, 'incomplete metric denominator')
    require((d == 0 and v is None) or (d > 0 and type(v) in (int, float)
            and math.isfinite(v) and math.isclose(v, n / d, rel_tol=1e-12, abs_tol=1e-12)),
            'metric value does not match numerator/denominator')


def metrics_in(value):
    if isinstance(value, dict):
        if {'numerator', 'denominator', 'value'} <= value.keys():
            metric(value)
        else:
            for child in value.values(): metrics_in(child)
    elif isinstance(value, list):
        for child in value: metrics_in(child)


def unique_step(record, key, value, exit_key='exit_code'):
    rows = [step for step in record['steps'] if step.get(key) == value]
    require(len(rows) == 1, 'missing or duplicate chain step: ' + value)
    step = rows[0]
    require(step.get('status') == 'completed' and type(step.get(exit_key)) is int and step[exit_key] == 0,
            'chain step not successfully completed: ' + value)
    return step


def weights(run):
    manifest = run['checkpoint_files_sha256']
    result = {name: manifest[name] for name in WEIGHT_NAMES}
    require(all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v) for v in result.values()),
            'missing adapter weight identity')
    return result


def verify_model(model, expected_weights):
    require(model['adapter_files_sha256'] == expected_weights and
            model['server_identity']['adapter_files_sha256'] == expected_weights,
            'evaluation model does not match selected adapter identity')
    require(model['server_identity']['prefix_caching'] is True, 'frozen evaluation prefix caching differs')


def inner(name):
    return f'reports/runs/{name}/{name}-execution/run.json'


def verify_existing_inputs(records, matrix):
    """Checks usable before future DPO/evaluation artifacts exist."""
    clean_path = inner('completion-unified-clean-v2')
    clean = records.read(clean_path, completed=True)
    sft_path = 'reports/runs/completion-sft-selection-v1/run.json'
    sft = records.read(sft_path, completed=True)
    runs = verify_selection(records, sft, 'sft', 4)
    for run in runs:
        require(run['data_run_sha256'] == records.sha(clean_path), 'SFT clean-run identity differs')
        require(run['input_counts'] == {s: clean[s + '_examples'] for s in ('train', 'validation')}, 'SFT input counts differ')
    require({(r['config']['lora_rank'], r['config']['learning_rate']) for r in runs} ==
            {(rank, lr) for rank in matrix['sft']['ranks'] for lr in matrix['sft']['learning_rates']}, 'SFT grid differs')
    prefs_path = inner('completion-preferences-n4-v1')
    prefs = records.read(prefs_path, completed=True)
    require(prefs['sft_run_sha256'] == sft['selected_training_run_sha256'], 'preferences policy differs from selected SFT')
    cfg = matrix['preferences']
    require(prefs['task_count'] == cfg['train_tasks'] + cfg['validation_tasks'] and
            prefs['samples_per_task'] == cfg['samples_per_task'] and prefs['temperature'] == cfg['temperature'] and
            prefs['actual_rollouts'] == prefs['task_count'] * prefs['samples_per_task'], 'preference rollout denominator differs')
    require(all(prefs['group_outcomes'][s]['groups'] == cfg[s + '_tasks'] for s in ('train','validation')),
            'preference split denominators differ')
    return clean, sft, prefs, runs


def verify_selection(records, selection, stage, count):
    require(selection['stage'] == stage and selection['test_or_anchor_selection'] is False and
            len(selection['candidates']) == count, 'wrong selection stage or candidate count')
    candidates = selection['candidates']
    require(len({records.relative(c['training_run']) for c in candidates}) == count, 'duplicate selected candidate path')
    runs = [records.linked(c['training_run'], c['run_sha256'], completed=True) for c in candidates]
    for candidate, run in zip(candidates, runs):
        require(run['training_performed'] is True and not run.get('profile_only') and
                type(run['optimizer_updates']) is int and run['optimizer_updates'] > 0, 'profile/partial cannot be a selected training run')
        require(candidate['selected_validation_loss'] == run['selected_validation_loss'], 'candidate validation loss differs')
    index = selection['selected_index']
    require(type(index) is int and 0 <= index < count, 'invalid selected index')
    require(records.relative(selection['selected_training_run']) == records.relative(candidates[index]['training_run']) and
            selection['selected_training_run_sha256'] == records.sha(candidates[index]['training_run']) and
            selection['selected_adapter_files_sha256'] == weights(runs[index]), 'selected run/adapter identity differs')
    return runs


def assemble(root=ROOT, records=None):
    records = records or Records(root)
    master_path = 'reports/runs/completion-agent-final-gpu-chain-v1/run.json'
    master = records.read(master_path, completed=True)
    evaluation_path = 'reports/runs/completion-final-evaluation-chain-v1/run.json'
    step = unique_step(master, 'label', 'fixed final evaluations', 'actual_exit_code')
    evaluation = records.linked(evaluation_path, step['run_sha256'], completed=True)
    matrix_path = 'data/manifests/completion_experiment_matrix.json'
    matrix = records.linked(matrix_path, evaluation['matrix_sha256'])
    protocol = records.linked(matrix['primary_protocol'], evaluation['source_manifest'][matrix['primary_protocol']])
    no_tool_protocol = records.linked(matrix['no_tool_protocol'], evaluation['source_manifest'][matrix['no_tool_protocol']])
    model_manifest_path = 'data/manifests/completion_qwen7b.json'
    model_manifest = records.linked(model_manifest_path, evaluation['source_manifest'][model_manifest_path])
    base_assets = {'model_id':model_manifest['model_id'], 'revision':model_manifest['revision'],
                   'files_sha256':{f['path']:f['sha256'] for f in model_manifest['files']}}
    require(base_assets['revision'] == matrix['base_model_revision'], 'frozen base revision differs')
    clean, sft, prefs, sft_runs = verify_existing_inputs(records, matrix)
    dpo_path = 'reports/runs/completion-dpo-selection-v1/run.json'
    dpo = records.linked(dpo_path, evaluation['selection_run_sha256'], completed=True)
    dpo_runs = verify_selection(records, dpo, 'dpo', 2)
    require({r['beta'] for r in dpo_runs} == set(matrix['dpo']['betas']), 'DPO beta grid differs')
    require(len(dpo['validation_rollouts']) == 2, 'two DPO validation rollouts required')
    for row in dpo['validation_rollouts']:
        require(row['split'] == 'validation' and row['task_count'] == 100 and
                row['task_manifest_sha256'] == protocol['tasks']['validation']['sha256'], 'DPO validation task identity differs')
        metric(row['strict_pass_at_1'], 100)
    for run in dpo_runs:
        require(run['sft_run_sha256'] == sft['selected_training_run_sha256'] and
                run['preference_run_sha256'] == records.sha(inner('completion-preferences-n4-v1')), 'DPO input lineage differs')
        require(run['input_counts'] == {s: prefs['group_outcomes'][s]['encoded_pairs'] for s in ('train','validation')}, 'DPO input count differs')
    grpo_path = 'reports/runs/completion-grpo-eight-steps-v1/run.json'
    grpo = records.read(grpo_path, completed=True)
    require(grpo['sft_run_sha256'] == sft['selected_training_run_sha256'] and
            grpo['preference_run_sha256'] == records.sha(inner('completion-preferences-n4-v1')), 'GRPO input lineage differs')
    require(grpo['optimizer_updates'] == matrix['grpo']['optimizer_steps'] and
            grpo['sampled_actions'] == grpo['group_count'] * matrix['grpo']['generations_per_group'], 'GRPO step/group counts differ')
    model_paths = {'base': None, 'sft': sft['selected_training_run'], 'dpo': dpo['selected_training_run'], 'grpo': grpo_path}
    require(set(evaluation['model_runs']) == set(model_paths), 'four evaluation model roles required')
    for name, path in model_paths.items():
        require((path is None and evaluation['model_runs'][name] is None) or (path is not None and
                records.relative(path) == records.relative(evaluation['model_runs'][name])), 'evaluation model path differs')
    model_weights = {'base': {}, 'sft': sft['selected_adapter_files_sha256'],
                     'dpo': dpo['selected_adapter_files_sha256'], 'grpo': weights(grpo)}
    model_run_shas = {name: records.sha(path) if path else None for name, path in model_paths.items()}
    expected_outputs = {f'reports/runs/completion-final-{name}-{kind}-v1' for name in model_paths for kind in ('test','anchors','no-tool')}
    expected_outputs.add('reports/runs/completion-five-frameworks-v1')
    require(len(evaluation['steps']) == 13 and {s['output'] for s in evaluation['steps']} == expected_outputs,
            'fixed thirteen evaluation jobs required')

    def child(output, operation, selected_weights):
        step = unique_step(evaluation, 'output', output)
        wrapper = records.linked(output + '/run.json', step['child_run_sha256'], completed=True)
        require(wrapper['operation'] == operation and wrapper['server_source_unchanged'] is True,
                'wrong or changed service wrapper')
        require(wrapper['server_identity']['adapter_files_sha256'] == selected_weights and
                wrapper['server_identity']['prefix_caching'] is True, 'wrapper model identity differs')
        jobs = wrapper['sampling_runs' if operation == 'sample' else 'inference_jobs']
        require(len(jobs) == 1, 'one exact child per fixed final job required')
        child_path = output + ('/sampling/run.json' if operation == 'sample' else '/' + Path(output).name + '-execution/run.json')
        require(records.relative(Path(jobs[0]['path']) / 'run.json') == child_path, 'wrapper child path differs')
        require(wrapper['artifacts_sha256'][Path(child_path).relative_to(output).as_posix()] == jobs[0]['run_sha256'],
                'wrapper child manifest differs')
        run = records.linked(child_path, jobs[0]['run_sha256'], completed=True)
        verify_model(run['model'], selected_weights)
        server = run['model']['server_identity']
        require(server_protocol(server) == server_protocol(wrapper['server_identity']) and
                server['assets'] == base_assets and server['manifest_sha256'] == records.sha(model_manifest_path),
                'service protocol or frozen base assets differ')
        return run, child_path

    result = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
        'scope': 'Actual frozen local completion experiment; synthetic environment, single seed, local teacher/Judge and community Windows vLLM; no claim of human review or universal quality',
        'cleaning': {k: clean[k] for k in ['candidate_coverage','funnel','encoded_variant_rows','encoded_unique_candidate_episodes','train_examples','validation_examples','general_examples','general_conversation_fraction','general_supervised_token_fraction','general_unique_user_prompts','descriptive_cross_comparison']},
        'sft': {'selection': {k: sft[k] for k in ['selected_index','selected_training_run_sha256','selected_adapter_files_sha256','candidates','rule']}, 'arms': []},
        'preferences': {k: prefs[k] for k in ['task_count','samples_per_task','temperature','actual_rollouts','group_outcomes','eligible_pairs','sft_run_sha256']},
        'dpo': {'selection': {k: dpo[k] for k in ['selected_index','selected_training_run_sha256','selected_adapter_files_sha256','candidates','validation_rollouts','rule']}, 'arms': []},
        'grpo': {k: grpo[k] for k in ['optimizer_updates','sampled_actions','group_count','homogeneous_groups','parameters_changed','sft_run_sha256','selection','peak_allocated_bytes','peak_reserved_bytes']}, 'final_models': {}}
    for family, selection, runs in [('sft',sft,sft_runs), ('dpo',dpo,dpo_runs)]:
        for candidate, run in zip(selection['candidates'], runs):
            result[family]['arms'].append({'run': records.relative(candidate['training_run']),
                **{k: run[k] for k in ['optimizer_updates','selected_validation_loss','input_counts','peak_allocated_bytes','peak_reserved_bytes']},
                'config': run.get('config',run.get('training_config')), 'beta': run.get('beta')})
    comparison_protocols = {}
    def common_protocol(scope, value):
        if scope in comparison_protocols:
            require(comparison_protocols[scope] == value, 'four-model ' + scope + ' inference protocol differs')
        else:
            comparison_protocols[scope] = value

    for name in model_paths:
        prefix = f'reports/runs/completion-final-{name}'
        main, path = child(prefix + '-test-v1', 'sample', model_weights[name])
        summary = records.linked(Path(path).parent / 'summary.json', main['artifacts_sha256']['summary.json'])
        require(main['task_count'] == 200 and main['task_manifest_sha256'] == protocol['tasks']['test']['sha256'] and
                summary['overall']['episodes'] == 200, 'incomplete or different primary test tasks')
        expected_config = {'split':'test','offset':0,'limit':200,'temperature':0.,'memory_mode':'full','max_new_tokens':256,'batch_size':4,'backend':'vllm'}
        require(all(main['config'][k] == v for k, v in expected_config.items()), 'primary inference configuration differs')
        common_protocol('primary', {'server':server_protocol(main['model']['server_identity']),
            **{k:main['config'][k] for k in ('seed','max_context','max_new_tokens','batch_size','memory_mode')}})
        metrics_in(summary); metric(summary['overall']['strict_pass_at_1'], 200)
        family_rows = summary['by_family'].values()
        require(sum(r['episodes'] for r in family_rows) == 200 and
                sum(r['strict_pass_at_1']['numerator'] for r in family_rows) == summary['overall']['strict_pass_at_1']['numerator'], 'primary family partition differs')
        for row in family_rows: metric(row['strict_pass_at_1'], row['episodes'])
        anchors, _ = child(prefix + '-anchors-v1', 'anchors', model_weights[name])
        require(anchors['count'] == 24 and anchors['anchor_manifest_sha256'] == protocol['general_anchors']['sha256'] and
                anchors['adapter_run_sha256'] == model_run_shas[name], 'anchor tasks/model lineage differs')
        require(anchors['temperature'] == 0. and anchors['max_new_tokens'] == 96, 'anchor inference budget differs')
        common_protocol('anchors', {'server':server_protocol(anchors['model']['server_identity']),
            **{k:anchors['model'][k] for k in ('seed','max_context')}, 'temperature':anchors['temperature'], 'max_new_tokens':anchors['max_new_tokens']})
        metric(anchors['accuracy'],24); metric(anchors['format_rate'],24)
        require(len(anchors['by_category']) == 4, 'four anchor categories required')
        for value in anchors['by_category'].values(): metric(value,6)
        require(sum(v['numerator'] for v in anchors['by_category'].values()) == anchors['accuracy']['numerator'], 'anchor category sum differs')
        nt, _ = child(prefix + '-no-tool-v1', 'no_tool', model_weights[name])
        require(nt['mode'] == 'diagnostic' and nt['split'] == 'test' and nt['task_count'] == 12 and nt['completed_episodes'] == 12 and
                nt['task_manifest_sha256'] == no_tool_protocol['tasks']['test']['sha256'] and
                nt['evaluation_contract'] == no_tool_protocol['evaluation_contract'] and
                nt['protocol_manifest_sha256'] == records.sha(matrix['no_tool_protocol']), 'no-tool task identity/count differs')
        require(nt['temperature'] == 0. and nt['max_new_tokens'] == 256, 'no-tool inference budget differs')
        common_protocol('no_tool', {'server':server_protocol(nt['model']['server_identity']),
            **{k:nt['model'][k] for k in ('seed','max_context')}, 'temperature':nt['temperature'], 'max_new_tokens':nt['max_new_tokens']})
        binding = nt['selection_binding']
        require(binding['selection_record_sha256'] == records.sha(dpo_path) and
                binding['diagnostic_adapter_run_sha256'] == model_run_shas[name] and
                binding['adapter_files_sha256'] == model_weights[name], 'no-tool selection identity differs')
        metrics_in(nt['summary']); metric(nt['summary']['strict_success'],12)
        metric(nt['summary']['refusal_success'],6); metric(nt['summary']['clarification_success'],6)
        result['final_models'][name] = {'primary':summary, 'anchors':{k:anchors[k] for k in ['accuracy','format_rate','by_category']},
            'no_tool':nt['summary'], 'source_commit':main['code_commit'], 'task_manifest_sha256':main['task_manifest_sha256'],
            'config':main['config'], 'model':main['model']}
    framework, _ = child('reports/runs/completion-five-frameworks-v1', 'planner', model_weights['dpo'])
    require(framework['tasks_per_arm'] == 26 and framework['split'] == 'validation' and
            set(framework['arms']) == set(matrix['framework_ablation']['arms']) and
            framework['task_manifest_sha256'] == protocol['framework']['sha256'] and
            framework['adapter_run_sha256'] == model_run_shas['dpo'], 'framework tasks/arms/model differ')
    for arm in framework['arms'].values(): metric(arm['strict_pass_at_1'],26)
    result['framework'] = {k:framework[k] for k in ['tasks_per_arm','split','arms','retrieval','task_manifest_sha256']}
    config_path = 'artifacts/completion-detached-launches/trained-adapter-throughput-v1/config.json'
    config = records.linked(config_path, master['throughput_config_sha256'])
    require(config['selection_run_sha256'] == records.sha(dpo_path) and config['selected_training_run_sha256'] == model_run_shas['dpo'] and
            config['selected_adapter_sha256'] == model_weights['dpo'], 'throughput launch selection identity differs')
    step = unique_step(master, 'label', 'actual selected adapter throughput', 'actual_exit_code')
    throughput = records.linked('reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json', step['run_sha256'], completed=True, probe=True)
    require(throughput['adapter_sha256'] == model_weights['dpo'] and throughput['model_inputs_unchanged'] is True and
            throughput['adapter_inputs_unchanged'] is True and throughput['source_sha256']['record_probe.py'] == config['record_probe_sha256'],
            'throughput model/source identity differs')
    require(throughput['prefix_caching'] is False and throughput['quantization'] == 'bitsandbytes' and throughput['dtype'] == 'bfloat16', 'throughput configuration differs')
    require(throughput['request_evidence_counts'] == {'requests_started':33,'raw_http_responses':33,'terminal_receipts':33}, 'throughput 32+1 request evidence incomplete')
    responses = throughput['responses']
    require(len(responses) == 2 and [r['concurrency'] for r in responses] == [1,4], 'two fixed throughput phases required')
    require(throughput['warmup']['index'] == -1 and throughput['warmup']['phase'] == 'warmup', 'warmup evidence missing')
    for row in responses:
        require(row['requests'] == 16 and len(row['raw_responses']) == 16 and
                {r['index'] for r in row['raw_responses']} == set(range(16)) and
                all(r['phase'] == 'concurrency-' + str(row['concurrency']) for r in row['raw_responses']), 'throughput request denominator/identity differs')
    result['throughput'] = {k:throughput[k] for k in ['startup_seconds','prefix_caching','quantization','dtype','adapter_sha256','environment','request_evidence_counts']}
    result['throughput']['responses'] = [{k:v for k,v in row.items() if k != 'raw_responses'} for row in responses]
    result['inference_protocols_sha256'] = {scope:digest(value) for scope,value in comparison_protocols.items()}
    require(records.unchanged(), 'input changed during assembly')
    result['inputs_sha256'] = dict(records.inputs)
    result['assembly_validation_scope'] = 'Existing parent/child, selection, summary and deployment SHA links plus fixed denominators/model/task identities; no model run, stochastic regeneration or full episode/raw-HTTP replay.'
    return result


def main():
    result = assemble()
    out = ROOT / 'reports/completion_results.json'
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(out)


if __name__ == '__main__': main()
