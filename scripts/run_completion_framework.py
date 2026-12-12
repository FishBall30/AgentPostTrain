"""Run the existing five-arm, six-tool framework with verified actual Qwen7B.

The frozen Day3 test has 12 tasks. It is NOT the separate new 200-task,
15-tool Base/SFT/DPO benchmark and its results must not be pooled with that set.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json,write_jsonl,read_jsonl
from agentposttrain.model_assets import sha256
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.completion_runtime_backend import CompletionRuntimeBackend
from agentposttrain.runtime import RuntimeConfig,run_episode
from agentposttrain.retrieval import BGEEncoder,ToolRetriever,RETRIEVAL_QUERIES
from agentposttrain.pipeline import evaluate_candidates


def verified_policy(path):
    run=json.loads(Path(path).read_text(encoding='utf-8'))
    if (run.get('status')!='completed' or run.get('exit_code')!=0 or not run.get('training_performed')
            or not run.get('source_unchanged') or run.get('profile_only')
            or run.get('framework') not in {'LLaMA-Factory','LLaMA-Factory DPO','TRL DPOTrainer','TRL GRPOTrainer'}
            or run.get('optimizer_updates',0)<=0):
        raise ValueError('completed actual SFT/DPO or predeclared GRPO final run required; not a numerical or discarded profile')
    folder=Path(run['adapter_directory'])
    for name,value in run['checkpoint_files_sha256'].items():
        if sha256(folder/name)!=value:raise ValueError('selected model artifact changed')
    for name in ('adapter_config.json','adapter_model.safetensors'):
        if not (folder/name).is_file():raise ValueError('actual safe adapter files required')
    return folder


def summary_was_visible(call):
    for message in call['messages']:
        if message['role']!='user':continue
        try:value=json.loads(message['content'])
        except (ValueError,TypeError):continue
        if type(value) is dict and value.get('kind')=='observed_state_summary':return True
    return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backend',choices=['hf','vllm'],default='hf')
    parser.add_argument('--endpoint',default='http://127.0.0.1:18732')
    parser.add_argument('--adapter-run',type=Path)
    parser.add_argument('--split',choices=['train','validation','test'],default='test')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if not 0<=args.limit<=12:parser.error('legacy split contains 12 tasks, limit must be 0..12')
    identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    record={'status':'running','started_at':now(),**identity,'scope':__doc__,'training_performed':False,
            'split':args.split,'limit':args.limit,'arms':{},'adapter_run_sha256':sha256(args.adapter_run) if args.adapter_run else None}
    write_json(folder/'run.json',record)
    try:
        source=ROOT/'reports/runs/20261206T123429164852+0800-day3/dataset/tasks.private.jsonl'
        expected=json.loads((ROOT/'data/manifests/day4_inputs.json').read_text(encoding='utf-8'))['files']['tasks.private.jsonl']['sha256']
        if sha256(source)!=expected:raise ValueError('frozen legacy task source changed')
        tasks=[t for t in read_jsonl(source) if t['split']==args.split]
        if args.limit:tasks=tasks[:args.limit]
        record['task_source_sha256']=expected;record['tasks_per_arm']=len(tasks)
        config=json.loads((ROOT/'configs/day5.json').read_text(encoding='utf-8'))
        write_json(folder/'effective_arms.json',config['arms'])
        encoder=BGEEncoder(ROOT/'artifacts/models/bge',ROOT/'data/manifests/day5_bge.json',device='cpu')
        retriever=ToolRetriever(encoder);write_json(folder/'retrieval_index.json',retriever.export())
        retrieval=[]
        for identifier,query,relevant in RETRIEVAL_QUERIES:
            ranked=retriever.search(query,config['retrieval_top_k'])
            retrieval.append({'id':identifier,'query':query,'relevant':relevant,'ranked':ranked,
                              'hits':len(set(relevant)&{r['tool_id'] for r in ranked}),'query_vector':retriever.last_query_vector})
        write_jsonl(folder/'retrieval_queries.jsonl',retrieval)
        record['retrieval']={'documents':54,'executable_tools':6,'discovery_only':48,'k':config['retrieval_top_k'],
            'queries':len(retrieval),'hits':sum(x['hits'] for x in retrieval),'relevant':sum(len(x['relevant']) for x in retrieval),
            'encoder':encoder.metadata(),'note':'original synthetic single-tool queries; not production retrieval recall'}
        adapter=verified_policy(args.adapter_run) if args.adapter_run else None
        cls=LocalQuantizedModel if args.backend=='hf' else LocalVLLMModel
        kwargs={} if args.backend=='hf' else {'endpoint':args.endpoint}
        engine=cls(ROOT/'artifacts/models/qwen7b',ROOT/'data/manifests/completion_qwen7b.json',adapter_path=adapter,**kwargs)
        backend=CompletionRuntimeBackend(engine,max_new_tokens=512);record['model']=backend.metadata()
        for arm in config['arms']:
            target=folder/arm['name'];target.mkdir();episodes=[];trajectories=[]
            for task in tasks:
                call_start=len(backend.calls);retrieval_start=len(retriever.calls);tick=time.perf_counter()
                cfg=RuntimeConfig(memory_mode=arm['memory_mode'],planner=arm['planner'],
                    top_k=config['retrieval_top_k'],max_steps=config['max_steps'],max_plan_steps=config['max_plan_steps'],
                    max_repeated_calls=config['max_repeated_calls'])
                episode=run_episode(task,backend,retriever=retriever if arm['retrieval'] else None,config=cfg)
                episode.update(backend_calls=backend.calls[call_start:],retrieval_calls=retriever.calls[retrieval_start:],
                               wall_seconds=time.perf_counter()-tick)
                write_json(target/(task['task_id']+'.json'),episode)
                episodes.append(episode);trajectories.append(episode['trajectory'])
                print(arm['name'],len(episodes),len(tasks),episode['stop_reason'],flush=True)
            evaluation=evaluate_candidates(tasks,trajectories)
            write_jsonl(target/'trajectories.jsonl',trajectories);write_json(target/'evaluation.json',evaluation)
            record['arms'][arm['name']]={'episodes':len(episodes),'metrics':evaluation['overall'],
                'actual_model_calls':sum(len(e['backend_calls']) for e in episodes),
                'actual_executed_tool_calls':sum(e['executed_tool_calls'] for e in episodes),
                'episodes_with_dropped_pairs':sum(e['memory']['dropped_pairs']>0 for e in episodes),
                'maximum_dropped_pairs':max(e['memory']['dropped_pairs'] for e in episodes),
                'maximum_retained_pairs':max(e['memory']['retained_pairs'] for e in episodes),
                'actual_model_calls_with_extractive_summary':sum(summary_was_visible(call) for e in episodes for call in e['backend_calls']),
                'plan_execution_complete':sum(e['plan_execution_complete'] for e in episodes),
                'stop_reasons':dict(Counter(e['stop_reason'] for e in episodes)),
                'note':'inspect runtime_trace and memory snapshots for actual tool calls/eviction; replay errors are separate'}
            write_json(folder/'run.json',record)
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest']);record['finished_at']=now()
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    record['artifacts_sha256']={p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file() and p!=folder/'run.json'}
    write_json(folder/'run.json',record);print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
