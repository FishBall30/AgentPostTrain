"""Actual model-planned parallel read-only tools on explicit train/validation variants.

CPython 3.14 client is required for bounded process-pool cleanup. The HTTP model
server may use its own pinned Python 3.13 environment. No final test is consumed.
"""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json,write_jsonl
from agentposttrain.completion_tasks import generate_tasks,digest
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.model_assets import sha256
from agentposttrain.parallel_read_control import run_parallel_episode
from agentposttrain.recorded_generation import recorded_batch
from run_completion_framework import verified_policy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backend',choices=['vllm'],default='vllm')
    parser.add_argument('--endpoint',default='http://127.0.0.1:18732')
    parser.add_argument('--split',choices=['train','validation'],required=True)
    parser.add_argument('--limit',type=int,default=3)
    parser.add_argument('--adapter-run',type=Path)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if sys.version_info<(3,14):parser.error('run this bounded ProcessPool client in the pinned Python 3.14 environment')
    if not 1<=args.limit<=8:parser.error('fixed small component audit limit must be 1..8')
    identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source before actual model run')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    record={'status':'running','started_at':now(),**identity,'training_performed':False,
        'scope':__doc__,'input_scope':'first requested order-family train/validation fixtures with a NEW explicit parallel-read public instruction; not the original single-order goal or 200-task benchmark',
        'split':args.split,'task_count':args.limit,'temperature':0.,'max_new_tokens':256,
        'synthetic_business_environment':True,'human_review':'pending','serial_fallback':False,
        'independence_scope':'three independent frozen initial snapshots, not concurrent writes or a live shared database'}
    write_json(folder/'run.json',record)
    completed=[]
    try:
        tasks=[task for task in generate_tasks() if task['split']==args.split and task['family']=='order'][:args.limit]
        if len(tasks)!=args.limit:raise ValueError('requested fixed component subset unavailable')
        write_jsonl(folder/'source_tasks.private.jsonl',tasks)
        record['source_task_manifest_sha256']=digest(tasks)
        adapter=verified_policy(args.adapter_run) if args.adapter_run else None
        engine=LocalVLLMModel(ROOT/'artifacts/models/qwen7b',ROOT/'data/manifests/completion_qwen7b.json',
                              endpoint=args.endpoint,adapter_path=adapter,seed=20261211)
        record['model']=engine.metadata()
        record['adapter_run_sha256']=sha256(args.adapter_run) if args.adapter_run else None
        write_json(folder/'run.json',record)
        class RecordedEngine:
            def __init__(self):self.count=0
            def generate(self,messages,*,temperature,max_new_tokens):
                label=f'parallel-model-{self.count:05d}';self.count+=1
                return recorded_batch(engine,messages,folder/'raw_model',label,
                                      temperature=temperature,max_new_tokens=max_new_tokens)
        wrapped=RecordedEngine()
        (folder/'episodes').mkdir()
        for index,task in enumerate(tasks):
            result=run_parallel_episode(task,wrapped,timeout_seconds=30,max_new_tokens=256)
            write_json(folder/'episodes'/f'{index:03d}.json',result)
            completed.append(result)
            record['completed_episodes']=len(completed)
            write_json(folder/'run.json',record)
            print({'completed':len(completed),'total':len(tasks),'strict_grounded_success':sum(r['status']=='completed' for r in completed)},flush=True)
        batches=[row['batch'] for row in completed if row.get('batch')]
        good_batches=[batch for batch in batches if batch['status']=='completed']
        successes=sum(row['status']=='completed' and row['final_grounded'] for row in completed)
        summary={'episodes':len(completed),'strict_grounded_success':{'numerator':successes,'denominator':len(completed),'value':successes/len(completed)},
            'model_calls':sum(len(row['model_calls']) for row in completed),
            'whole_batch_preflight_passed':sum(batch['preflight_passed'] for batch in batches),
            'actual_confirmed_tool_calls':sum(batch['tool_calls_executed_confirmed'] for batch in batches),
            'unconfirmed_tool_calls':sum(batch['tool_calls_unconfirmed'] for batch in batches),
            'completed_read_batches':len(good_batches),
            'batches_with_three_distinct_pids':sum(batch.get('distinct_worker_pids')==3 for batch in good_batches),
            'batches_with_all_workers_ready_before_first_tool':sum(batch.get('all_workers_ready_before_first_call') is True for batch in good_batches),
            'batches_with_actual_short_tool_overlap':sum(batch.get('maximum_actual_tool_call_overlap',0)>1 for batch in good_batches),
            'interpretation':'process dispatch, ready barrier and actual short-call overlap are separately measured; no speedup claim; whole-model tasks use real Qwen outputs, not scripted plans'}
        write_json(folder/'summary.json',summary)
        record.update(status='completed',exit_code=0,summary=summary)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest'])
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    record['finished_at']=now()
    record['artifacts_sha256']={p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file() and p.name!='run.json'}
    write_json(folder/'run.json',record)
    print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
