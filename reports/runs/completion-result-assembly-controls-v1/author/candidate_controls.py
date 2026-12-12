"""CPU-only candidate checks: real existing inputs and synthetic future schemas."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import traceback

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
CANDIDATE = OUT / 'staging/assemble_agent_results.py'
spec = importlib.util.spec_from_file_location('assembly_candidate', CANDIDATE)
candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)
COMMON = {'status':'completed', 'source_unchanged':True, 'exit_code':0}


class Fixture(candidate.Records):
    def __init__(self):
        super().__init__(REPO); self.files = {}

    def raw(self, path):
        return self.files[self.relative(path)]

    def put(self, path, value):
        self.files[self.relative(path)] = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()

    def get(self, path):
        return json.loads(self.raw(path))

    def hash(self, path):
        return candidate.digest_bytes(self.raw(path))

    def real(self, path):
        self.files[self.relative(path)] = self.path(path).read_bytes()


def metric(d): return {'numerator':0, 'denominator':d, 'value':0.0}


def fixtures():
    f = Fixture()
    for path in ('data/manifests/completion_experiment_matrix.json','data/manifests/completion_protocol.json',
                 'data/manifests/completion_qwen7b.json',
                 'data/manifests/completion_no_tool_protocol.json',candidate.inner('completion-unified-clean-v2'),
                 'reports/runs/completion-sft-selection-v1/run.json',candidate.inner('completion-preferences-n4-v1')):
        f.real(path)
    sft = f.get('reports/runs/completion-sft-selection-v1/run.json')
    for row in sft['candidates']: f.real(row['training_run'])
    prefs = f.get(candidate.inner('completion-preferences-n4-v1'))
    protocol = f.get('data/manifests/completion_protocol.json')
    nt_protocol = f.get('data/manifests/completion_no_tool_protocol.json')
    manifest = f.get('data/manifests/completion_qwen7b.json')
    common_server = {'prefix_caching':True, 'assets':{'model_id':manifest['model_id'],'revision':manifest['revision'],
        'files_sha256':{v['path']:v['sha256'] for v in manifest['files']}},
        'manifest_sha256':f.hash('data/manifests/completion_qwen7b.json'),'sampling':{'top_p':.95}}
    dpo_path = 'reports/runs/completion-dpo-selection-v1/run.json'
    dpo_weights = {name: str(i+1)*64 for i,name in enumerate(candidate.WEIGHT_NAMES)}
    dpo = {**COMMON, 'stage':'dpo','test_or_anchor_selection':False,'selected_index':0,
           'selected_adapter_files_sha256':dpo_weights,'candidates':[], 'validation_rollouts':[], 'rule':'synthetic fixture'}
    for index,beta in enumerate((.1,.2)):
        path = f'artifacts/completion-result-assembly-review/synthetic-dpo-{index}.json'
        row = {**COMMON,'training_performed':True,'profile_only':False,'optimizer_updates':12,
               'selected_validation_loss':.5,'training_config':{},'beta':beta,'input_counts':{'train':22,'validation':6},
               'peak_allocated_bytes':1,'peak_reserved_bytes':1,'checkpoint_files_sha256':dpo_weights,
               'sft_run_sha256':sft['selected_training_run_sha256'],
               'preference_run_sha256':f.hash(candidate.inner('completion-preferences-n4-v1'))}
        f.put(path,row)
        dpo['candidates'].append({'training_run':str(REPO/path),'run_sha256':f.hash(path),'selected_validation_loss':.5})
        dpo['validation_rollouts'].append({'split':'validation','task_count':100,
            'task_manifest_sha256':protocol['tasks']['validation']['sha256'],'strict_pass_at_1':metric(100)})
    dpo.update(selected_training_run=dpo['candidates'][0]['training_run'],selected_training_run_sha256=dpo['candidates'][0]['run_sha256'])
    f.put(dpo_path,dpo)
    grpo_path = 'reports/runs/completion-grpo-eight-steps-v1/run.json'
    grpo_weights = {name:str(i+3)*64 for i,name in enumerate(candidate.WEIGHT_NAMES)}
    f.put(grpo_path,{**COMMON,'optimizer_updates':8,'sampled_actions':32,'group_count':8,'homogeneous_groups':0,
        'parameters_changed':True,'sft_run_sha256':sft['selected_training_run_sha256'],
        'preference_run_sha256':f.hash(candidate.inner('completion-preferences-n4-v1')),
        'selection':'predeclared final small-run checkpoint; no validation/test selection',
        'peak_allocated_bytes':1,'peak_reserved_bytes':1,'checkpoint_files_sha256':grpo_weights})
    model_paths = {'base':None,'sft':sft['selected_training_run'],'dpo':dpo['selected_training_run'],'grpo':str(REPO/grpo_path)}
    models = {'base':{},'sft':sft['selected_adapter_files_sha256'],'dpo':dpo_weights,'grpo':grpo_weights}
    jobs = []
    for name in model_paths:
        prefix = f'reports/runs/completion-final-{name}'
        model_sha = f.hash(model_paths[name]) if model_paths[name] else None
        model = {'adapter_files_sha256':models[name], 'server_identity':{**common_server,'adapter_files_sha256':models[name]},
                 'seed':20261211,'max_context':4096}
        for kind,operation in [('test','sample'),('anchors','anchors'),('no-tool','no_tool')]:
            output = prefix + '-' + kind + '-v1'
            path = output + ('/sampling/run.json' if kind == 'test' else '/'+Path(output).name+'-execution/run.json')
            if kind == 'test':
                summary = {'overall':{'episodes':200,'strict_pass_at_1':metric(200)},
                           'by_family':{'synthetic':{'episodes':200,'strict_pass_at_1':metric(200)}}}
                f.put(Path(path).parent/'summary.json',summary)
                row = {**COMMON,'task_count':200,'code_commit':'synthetic','model':model,
                    'task_manifest_sha256':protocol['tasks']['test']['sha256'],
                    'config':{'split':'test','offset':0,'limit':200,'temperature':0.,'memory_mode':'full','max_new_tokens':256,'batch_size':4,'backend':'vllm','seed':20261211,'max_context':4096},
                    'artifacts_sha256':{'summary.json':f.hash(Path(path).parent/'summary.json')}}
            elif kind == 'anchors':
                row = {**COMMON,'model':model,'count':24,'anchor_manifest_sha256':protocol['general_anchors']['sha256'],
                    'temperature':0.,'max_new_tokens':96,
                    'adapter_run_sha256':model_sha,'accuracy':metric(24),'format_rate':metric(24),
                    'by_category':{str(i):metric(6) for i in range(4)}}
            else:
                row = {**COMMON,'model':{**model,'seed':20261212},'mode':'diagnostic','split':'test','task_count':12,'completed_episodes':12,
                    'temperature':0.,'max_new_tokens':256,
                    'task_manifest_sha256':nt_protocol['tasks']['test']['sha256'],'evaluation_contract':nt_protocol['evaluation_contract'],
                    'protocol_manifest_sha256':f.hash('data/manifests/completion_no_tool_protocol.json'),
                    'selection_binding':{'selection_record_sha256':f.hash(dpo_path),'diagnostic_adapter_run_sha256':model_sha,'adapter_files_sha256':models[name]},
                    'summary':{'strict_success':metric(12),'refusal_success':metric(6),'clarification_success':metric(6)}}
            f.put(path,row)
            jobs.append((output,path,operation,models[name]))
    output = 'reports/runs/completion-five-frameworks-v1'; path = candidate.inner('completion-five-frameworks-v1')
    f.put(path,{**COMMON,'model':{'adapter_files_sha256':dpo_weights,'server_identity':{**common_server,'adapter_files_sha256':dpo_weights}},
        'tasks_per_arm':26,'split':'validation','task_manifest_sha256':protocol['framework']['sha256'],
        'adapter_run_sha256':f.hash(model_paths['dpo']),'retrieval':{},
        'arms':{name:{'strict_pass_at_1':metric(26)} for name in f.get('data/manifests/completion_experiment_matrix.json')['framework_ablation']['arms']}})
    jobs.append((output,path,'planner',dpo_weights))
    config_path = 'artifacts/completion-detached-launches/trained-adapter-throughput-v1/config.json'
    f.put(config_path,{'selection_run_sha256':f.hash(dpo_path),'selected_training_run_sha256':f.hash(model_paths['dpo']),
        'selected_adapter_sha256':dpo_weights,'record_probe_sha256':'e'*64})
    throughput_path = 'reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json'
    f.put(throughput_path,{'status':'completed','source_unchanged':True,'model_inputs_unchanged':True,'adapter_inputs_unchanged':True,
        'adapter_sha256':dpo_weights,'source_sha256':{'record_probe.py':'e'*64},'startup_seconds':1.,
        'prefix_caching':False,'quantization':'bitsandbytes','dtype':'bfloat16','environment':{},
        'request_evidence_counts':{'requests_started':33,'raw_http_responses':33,'terminal_receipts':33},
        'warmup':{'index':-1,'phase':'warmup'},'responses':[{'concurrency':c,'requests':16,
            'raw_responses':[{'index':i,'phase':'concurrency-'+str(c)} for i in range(16)]} for c in (1,4)]})
    f.jobs,f.model_paths = jobs,model_paths
    seal(f)
    return f


def seal(f):
    """Rebind synthetic parent SHA after semantic mutations to reach each guard."""
    steps=[]
    for output,path,operation,weights in f.jobs:
        if operation=='sample':
            row=f.get(path); row['artifacts_sha256']['summary.json']=f.hash(Path(path).parent/'summary.json'); f.put(path,row)
        wrapper={**COMMON,'operation':operation,'server_source_unchanged':True,
            'server_identity':f.get(path)['model']['server_identity'],
            'artifacts_sha256':{Path(path).relative_to(output).as_posix():f.hash(path)},
            'sampling_runs':[],'inference_jobs':[]}
        wrapper['sampling_runs' if operation=='sample' else 'inference_jobs']=[{'path':str(REPO/Path(path).parent),'run_sha256':f.hash(path)}]
        f.put(output+'/run.json',wrapper)
        steps.append({'status':'completed','exit_code':0,'output':output,'child_run_sha256':f.hash(output+'/run.json')})
    evaluation_path='reports/runs/completion-final-evaluation-chain-v1/run.json'
    f.put(evaluation_path,{**COMMON,'matrix_sha256':f.hash('data/manifests/completion_experiment_matrix.json'),
        'source_manifest':{p:f.hash(p) for p in ('data/manifests/completion_protocol.json','data/manifests/completion_no_tool_protocol.json','data/manifests/completion_qwen7b.json')},
        'selection_run_sha256':f.hash('reports/runs/completion-dpo-selection-v1/run.json'),'model_runs':f.model_paths,'steps':steps})
    throughput_path='reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json'
    f.put('reports/runs/completion-agent-final-gpu-chain-v1/run.json',{**COMMON,
        'throughput_config_sha256':f.hash('artifacts/completion-detached-launches/trained-adapter-throughput-v1/config.json'),
        'steps':[{'label':label,'status':'completed','actual_exit_code':0,'run_sha256':f.hash(path)} for label,path in
                 [('fixed final evaluations',evaluation_path),('actual selected adapter throughput',throughput_path)]]})


def main():
    before=candidate.digest_bytes(CANDIDATE.read_bytes())
    real=candidate.Records(REPO)
    matrix=real.read('data/manifests/completion_experiment_matrix.json')
    clean,sft,prefs,runs=candidate.verify_existing_inputs(real,matrix)
    real_result={'clean_rows':{s:clean[s+'_examples'] for s in ('train','validation')},'sft_arms':len(runs),
                 'preference_tasks':prefs['task_count'],'preference_rollouts':prefs['actual_rollouts'],'inputs_sha256':dict(real.inputs)}
    base=fixtures(); result=candidate.assemble(REPO,base)
    controls={'schema_positive':{'accepted':True,'models':len(result['final_models']),
        'throughput_exit_code_absent': 'exit_code' not in base.get('reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json')}}
    tests=[('primary_metric_denominator_199','reports/runs/completion-final-base-test-v1/sampling/summary.json',lambda r:r['overall']['strict_pass_at_1'].update(denominator=199)),
           ('anchors_metric_denominator_23',candidate.inner('completion-final-base-anchors-v1'),lambda r:r['accuracy'].update(denominator=23)),
           ('primary_model_adapter_mismatch','reports/runs/completion-final-dpo-test-v1/sampling/run.json',lambda r:r['model'].update(adapter_files_sha256={})),
           ('primary_task_identity_mismatch','reports/runs/completion-final-sft-test-v1/sampling/run.json',lambda r:r.update(task_manifest_sha256='0'*64)),
           ('throughput_no_responses','reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json',lambda r:r.update(responses=[],request_evidence_counts={})),
           ('existing_candidate_bound_sha_mismatch',sft['candidates'][0]['training_run'],lambda r:r.update(selected_validation_loss=999.)),
           ('primary_seed_mismatch','reports/runs/completion-final-dpo-test-v1/sampling/run.json',lambda r:r['config'].update(seed=7)),
           ('primary_server_protocol_mismatch','reports/runs/completion-final-dpo-test-v1/sampling/run.json',lambda r:r['model']['server_identity']['sampling'].update(top_p=.9))]
    for name,path,change in tests:
        current=deepcopy(base);current.inputs={};row=current.get(path);change(row);current.put(path,row);seal(current)
        try:
            candidate.assemble(REPO,current)
            controls[name]={'accepted':True}
        except ValueError as exc:
            controls[name]={'accepted':False,'error':str(exc)}
    good=all(not controls[name]['accepted'] for name,_,_ in tests) and candidate.digest_bytes(CANDIDATE.read_bytes())==before
    record={'status':'completed' if good else 'failed','exit_code':0 if good else 1,
        'scope':'Author stdlib CPU controls. Existing clean/SFT/preferences read from real immutable records. Future DPO/GRPO/evaluation/throughput records are explicitly synthetic writer-schema fixtures, not produced results. No actual assembler main/output, chain, model or GPU execution.',
        'candidate_sha256':before,'source_unchanged':candidate.digest_bytes(CANDIDATE.read_bytes())==before,
        'existing_real_inputs':real_result,'controls':controls,'script_sha256':candidate.digest_bytes(Path(__file__).read_bytes())}
    target=OUT/'candidate-controls-v3';target.mkdir(exist_ok=False)
    (target/'run.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':record['status'],'controls':controls}))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
