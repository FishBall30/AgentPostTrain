"""Record the explicitly requested pause; do not mutate original run files."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import verify_source

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def rows(path):
    with (gzip.open(path,'rt',encoding='utf8') if path.suffix=='.gz' else path.open(encoding='utf8')) as stream:
        return [json.loads(line) for line in stream if line.strip()]

def write(name,value):
    (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

sampling=ROOT/'reports/runs/completion-dpo-beta01-v2-validation/sampling'
run=read(sampling/'run.json')
tasks=rows(sampling/'tasks.private.jsonl')
terminal_files=sorted((sampling/'episodes').glob('terminal-*.jsonl.gz'))
terminals=[r for path in terminal_files for r in rows(path)]
cohort_files=sorted((sampling/'episodes').glob('batch-*.jsonl.gz'))
cohorts=[r for path in cohort_files for r in rows(path)]
raw_files=sorted((sampling/'episodes').glob('raw-model-batch-*.jsonl.gz'))
raw=[r for path in raw_files for r in rows(path)]
assert run['status']=='running' and run.get('exit_code') is None
assert len(tasks)==run['task_count']==100
assert len(terminals)==len({r['task_id'] for r in terminals})
assert len(cohorts)==len({r['task_id'] for r in cohorts})
for i,path in enumerate(terminal_files):
    assert path.name==f'terminal-{i:05d}.jsonl.gz'
assert [r['task_id'] for r in terminals]==[t['task_id'] for t in tasks[:len(terminals)]]
assert [r['task_id'] for r in cohorts]==[r['task_id'] for r in terminals[:len(cohorts)]]
assert cohorts==terminals[:len(cohorts)]
assert verify_source(ROOT,run['source_manifest'])
after=read(HERE/'processes-after-stop.json')
assert after['owned_processes_alive']==[] and after['port_listeners']==[]
source_runs={}
for name in ('completion-post-sft-chain-v3','completion-agent-final-gpu-chain-v1',
             'completion-dpo-beta01-v2-validation'):
    path=ROOT/'reports/runs'/name/'run.json'
    value=read(path)
    assert value['status'] in ('running','waiting')
    assert verify_source(ROOT,value['source_manifest'])
    source_runs[name]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),
                       'original_status':value['status'],'original_exit_code':value.get('exit_code'),
                       'source_unchanged_at_pause':True}

supervisors={}
for name in ('post-sft-chain-v3','final-gpu-chain-v1'):
    path=ROOT/'reports/runs'/('completion-detached-'+name)/'supervisor.json'
    value=read(path)
    assert value['status']=='failed' and value['actual_process_exit_code']==1
    supervisors[name]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),
                       'actual_owned_child_process_exit_code':1,
                       'cause':'explicit user-requested controlled process-tree termination',
                       'not_a_model_quality_failure':True}

archive=HERE/'unexecuted_delivery_helpers';archive.mkdir(exist_ok=False)
helpers=['assemble_agent_results.py','assemble_three_cases.py','plot_agent_completion.py',
         'build_agent_delivery.py','package_selected_adapter.py','final_evaluation_chain.py',
         'prepare_throughput.py']
for name in helpers:
    source=ROOT/'artifacts/completion-detached-launches'/name
    shutil.copyfile(source,archive/name)
for name in ('completion_reproduction.md','test_dpo_allocator.py'):
    shutil.copyfile(ROOT/'artifacts/completion-final-docs-work'/name,archive/name)
write('unexecuted_helper_manifest.json',{
    'scope':'Pause backup of prepared delivery sources, not integrated production or proof of final model runs. Some helpers have separate recorded CPU controls; packaging has an unresolved binding guard noted below.',
    'files':{p.name:sha(p) for p in sorted(archive.iterdir())},
    'known_open_review':'package_selected_adapter.py must authenticate completion_results.inputs_sha256 and the exact selection/training/test bindings and score denominator before any future packaging or release. No patch/control/packaging/release executed in this review.',
    'portable_staging':'artifacts/completion-portable-data-work/delivery_manifest.json; six integration files remain unmerged; source snapshots and author/owner controls already public in completion-portable-data-controls-v1 and completion-portable-data-review-v1.'})

termids={r['task_id'] for r in terminals}
unfinished=sorted({r['input_index'] for r in raw if r['task_id'] not in termids})
remaining=[{'index':i,'task_id':task['task_id']} for i,task in enumerate(tasks) if i>=len(terminals)]
artifacts={p.relative_to(sampling).as_posix():sha(p) for p in sorted(sampling.rglob('*')) if p.is_file()}
wrapper= sampling.parent
wrapper_artifacts={p.relative_to(wrapper).as_posix():sha(p) for p in sorted(wrapper.rglob('*')) if p.is_file() and not p.is_relative_to(sampling)}
assert not (ROOT/'reports/runs/completion-dpo-beta02-v2').exists()
assert not (ROOT/'reports/runs/completion-grpo-eight-steps-v1').exists()
assert not (ROOT/'reports/runs/completion-final-evaluation-chain-v1').exists()
record={
    'schema_version':1,'status':'paused_by_user','observed_at':datetime.now(timezone.utc).isoformat(),
    'reason':'User explicitly requested saving progress and pausing until next time; root relayed this instruction. No attempt to finish all100 before stopping.',
    'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    'original_runs':source_runs,'supervisors':supervisors,
    'process_observation_path':'reports/runs/completion-user-pause-20261212-v1/processes-after-stop.json',
    'process_observation_sha256':sha(HERE/'processes-after-stop.json'),
    'sampling':{'original_run_path':(sampling/'run.json').relative_to(ROOT).as_posix(),
        'original_run_sha256':sha(sampling/'run.json'),'source_unchanged_at_pause':True,
        'original_status':'running','inner_exit_code_observed':False,'inner_actual_exit_code':None,
        'fixed_task_count':100,'terminal_prefix_count':len(terminals),'cohort_prefix_count':len(cohorts),
        'terminal_strict_successes':sum(r['evaluation']['success'] for r in terminals),
        'cohort_files':len(cohort_files),'raw_model_batch_count':len(raw_files),'raw_model_outputs':len(raw),
        'raw_outputs_by_task':dict(Counter(r['task_id'] for r in raw)),
        'unfinished_input_indices_with_persisted_raw':unfinished,
        'remaining_fixed_tasks':remaining,'resume_offset_from_terminal_prefix':len(terminals),
        'resume_limit':100-len(terminals),'artifacts_sha256':artifacts,
        'wrapper_artifacts_sha256':wrapper_artifacts},
    'future_recovery_policy':[
        'Do not relabel original running records as completed, and do not use47partial validation as100 denominator.',
        'Preserve all completed terminal tasks regardless of success. Resume only missing indices in original fixed order with same adapter/source/protocol; any unclosed raw prefix remains an interrupted attempt, not selected best output.',
        'The current DPO selector requires one completed100 evaluation. Before resuming, implement/review explicit user-pause authentication and complete fixed-union aggregation, or explicitly record another policy before any new outputs; existing historical reader turn-interruption type must not be reused dishonestly.',
        'No new training, evaluation, packaging or release begins until the user resumes. Keep completed beta01 training, SFT, clean and preferences unchanged.',
        'After beta01 full validation: beta02 same22/6 pairs and2epochs;100 validation; DPO selection;8step GRPO; four200/24/12; five26 framework arms; selected adapter throughput; final delivery and release.'
    ],
    'final_model_runs_started':False,'beta02_started':False,'grpo_started':False,
    'limitations':['Partial success count is progress telemetry only, not a fixed100 validation score or model selection result.',
                   'Only supervisor child exit1 is directly observed. Killed nested sampler did not serialize its own exit; its original running/unknown code is retained.']}
write('pause_receipt.json',record)
write('archive_manifest.json',{'scope':'All files present in this pause folder after finalization, excluding this manifest itself',
    'artifacts_sha256':{p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='archive_manifest.json'}})
print(json.dumps({k:record['sampling'][k] for k in ('terminal_prefix_count','cohort_prefix_count','terminal_strict_successes','raw_model_batch_count','raw_model_outputs','unfinished_input_indices_with_persisted_raw','resume_offset_from_terminal_prefix','resume_limit')},indent=2))
