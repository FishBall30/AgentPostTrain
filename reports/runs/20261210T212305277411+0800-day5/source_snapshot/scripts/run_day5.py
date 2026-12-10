"""Real Qwen/BGE inference on frozen synthetic tasks; no SFT/DPO or vLLM claim."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.model_assets import verify_model,sha256
from agentposttrain.pipeline import read_jsonl,evaluate_candidates,write_jsonl
from agentposttrain.retrieval import BGEEncoder,ToolRetriever,RETRIEVAL_QUERIES
from agentposttrain.tasks import digest
from setup_day5 import write,now


def percentile(values, q):
    if not values:return None
    values=sorted(values);return values[min(len(values)-1, max(0,int((len(values)-1)*q)))]


def run(output, split, limit, only_retrieval=False):
    # Imports are lazy so --help works without torch or model files.
    from agentposttrain.inference import TransformersBackend
    from agentposttrain.runtime import RuntimeConfig,run_episode
    config=json.loads((ROOT/'configs/day5.json').read_text(encoding='utf-8'))
    output.mkdir(parents=True,exist_ok=False)
    write(output/'config.json',config)
    record={'status':'running','started_at':now(),'split':split,'limit':limit,
            'data_origin':'original_synthetic_scripted_tasks; new real model responses',
            'training_performed':False,'vllm_served':False,'arms':{},'model_inference_performed':False}
    write(output/'run.json',record)
    try:
        paths={key:ROOT/'artifacts/models'/key for key in ('qwen','bge')}
        manifests={key:ROOT/'data/manifests'/('day5_'+key+'.json') for key in paths}
        record['assets']={key:verify_model(paths[key],manifests[key]) for key in paths}
        encoder=BGEEncoder(paths['bge'],manifests['bge'],device='cuda')
        retriever=ToolRetriever(encoder)
        write(output/'retrieval_index.json',retriever.export())
        retrieval_rows=[]
        for identity,query,expected in RETRIEVAL_QUERIES:
            ranked=retriever.search(query,config['retrieval_top_k'])
            actual=[r['tool_id'] for r in ranked]
            retrieval_rows.append({'id':identity,'query':query,'expected':expected,'ranked':ranked,
                                   'hits':len(set(expected)&set(actual)), 'relevant':len(expected)})
        write_jsonl(output/'retrieval_results.jsonl',retrieval_rows)
        record['retrieval']={'catalog_documents':54,'executable_tools':6,'discovery_only_documents':48,
                             'queries':len(retrieval_rows),'k':config['retrieval_top_k'],
                             'recall_at_k':sum(r['hits'] for r in retrieval_rows)/sum(r['relevant'] for r in retrieval_rows),
                             'scope':'12 original single-tool queries, not a production retrieval benchmark'}
        record['model_inference_performed']=True
        if not only_retrieval:
            source=ROOT/'reports/runs/20261206T123429164852+0800-day3/dataset/tasks.private.jsonl'
            manifest=json.loads((ROOT/'data/manifests/day4_inputs.json').read_text(encoding='utf-8'))
            expected=manifest['files']['tasks.private.jsonl']['sha256']
            if sha256(source)!=expected: raise ValueError('frozen task source changed')
            tasks=[t for t in read_jsonl(source) if t['split']==split]
            if limit: tasks=tasks[:limit]
            record['task_source_sha256']=expected
            record['task_ids']=[t['task_id'] for t in tasks]
            backend=TransformersBackend(paths['qwen'],manifests['qwen'],
                                        max_new_tokens=config['max_new_tokens'],
                                        max_context_tokens=config['max_input_tokens'],seed=config['seed'])
            for arm in config['arms']:
                arm_dir=output/arm['name'];arm_dir.mkdir()
                trajectories=[];episodes=[];model_calls=[]
                for task in tasks:
                    start=len(backend.calls);retrieval_start=len(retriever.calls);tick=time.perf_counter()
                    cfg=RuntimeConfig(memory_mode=arm['memory_mode'],planner=arm['planner'],
                                      top_k=config['retrieval_top_k'],max_steps=config['max_steps'],
                                      max_plan_steps=config['max_plan_steps'],max_repeated_calls=config['max_repeated_calls'])
                    episode=run_episode(task,backend,retriever=retriever if arm['retrieval'] else None,config=cfg)
                    episode['wall_seconds']=time.perf_counter()-tick
                    episode['backend_calls']=backend.calls[start:]
                    episode['retrieval_calls']=retriever.calls[retrieval_start:]
                    trajectories.append(episode['trajectory']);episodes.append(episode)
                    model_calls.extend(episode['backend_calls'])
                    write(arm_dir/(task['task_id']+'.json'),episode)
                    print(arm['name'],task['task_id'],episode.get('stop_reason'),round(episode['wall_seconds'],3),flush=True)
                write_jsonl(arm_dir/'trajectories.jsonl',trajectories)
                evaluation=evaluate_candidates(tasks,trajectories)
                write(arm_dir/'evaluation.json',evaluation)
                times=[e['wall_seconds'] for e in episodes]
                # Backend field schema is stable; only actually reported token
                # counts are aggregated. Absent usage is unknown, never zero.
                usage=[c.get('usage') for c in model_calls]
                complete_usage=all(type(u) is dict and type(u.get('prompt_tokens')) is int and type(u.get('completion_tokens')) is int for u in usage)
                summary={'episodes':len(tasks),'model_calls':len(model_calls),'metrics':evaluation['overall'],
                         'stop_reasons':dict(Counter(e.get('stop_reason') for e in episodes)),
                         'episode_seconds_median':statistics.median(times),'episode_seconds_p95':percentile(times,.95),
                         'prompt_tokens':sum(u['prompt_tokens'] for u in usage) if complete_usage else None,
                         'completion_tokens':sum(u['completion_tokens'] for u in usage) if complete_usage else None,
                         'usage_complete':complete_usage,
                         'timing_scope':'sequential local requests including runtime overhead; not server throughput or TTFT'}
                record['arms'][arm['name']]=summary
                write(output/'run.json',record)
            record['qwen_backend']=backend.metadata()
            record['qwen_assets_unchanged']=backend.verify_unchanged()==record['assets']['qwen']
            if not record['qwen_assets_unchanged']: raise ValueError('Qwen assets changed during inference')
        record['bge_assets_unchanged']=verify_model(paths['bge'],manifests['bge'])==record['assets']['bge']
        if not record['bge_assets_unchanged']: raise ValueError('BGE assets changed during inference')
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
        raise
    finally:
        record['finished_at']=now();write(output/'run.json',record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split',choices=['train','validation','test'],default='test')
    parser.add_argument('--limit',type=int,default=0,help='Development subset only; 0 means all tasks in split.')
    parser.add_argument('--retrieval-only',action='store_true')
    args=parser.parse_args()
    if args.output.exists() or not 0<=args.limit<=12: parser.error('new output path and limit 0..12 required')
    try:
        record=run(args.output,args.split,args.limit,args.retrieval_only)
        print(json.dumps({'status':record['status'],'record':str(args.output/'run.json')}));return 0
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);return 1

if __name__=='__main__':raise SystemExit(main())
