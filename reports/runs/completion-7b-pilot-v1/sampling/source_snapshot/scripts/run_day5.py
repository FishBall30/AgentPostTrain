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


def write_results(output,record):
    if record['retrieval_only']:
        lines=['# Day 5 actual BGE retrieval results','',
               'BGE GPU encoding only; Qwen was not loaded and no Agent episodes or training ran.',
               'BGE Recall@6: '+str(record['retrieval']['recall_at_k'])+' on 12 synthetic single-tool queries; 54 documents, 6 executable tools.',
               'See retrieval_index.json and retrieval_results.jsonl for saved vectors and rankings.']
        (output/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
        return
    lines=['# Day 5 actual inference results','',
           'Original Qwen Instruct; no project SFT/DPO. Synthetic frozen tasks. '+
           'These are sequential client measurements, not vLLM throughput.', '',
           '| Arm | Successful episodes | Model calls | Prompt tokens | Generated tokens | Median episode seconds |',
           '| --- | --- | --- | --- | --- | --- |']
    for name,arm in record['arms'].items():
        metric=arm['metrics']['episode_success_rate']
        lines.append(f"| {name} | {metric['numerator']}/{metric['denominator']} | {arm['model_calls']} | "
                     f"{arm['prompt_tokens']} | {arm['completion_tokens']} | {arm['episode_seconds_median']:.3f} |")
    lines += ['', 'Split: '+record['split']+'. Selection: '+record['effective_selection']['policy']+'.',
              'The first episode in the first arm includes cold Qwen loading. Failed/short trajectories can consume fewer tokens without being more efficient.',
              'BGE Recall@6: '+str(record['retrieval']['recall_at_k'])+' on 12 synthetic single-tool queries; 54 documents, 6 executable tools.',
              'See per-arm evaluation.json and per-task records for raw model responses, guards, tool observations, usage and replay issues.']
    (output/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')


def run(output, split, limit, only_retrieval=False, backend_kind='transformers', base_url=None, api_key_env=None):
    # Imports are lazy so --help works without torch or model files.
    from agentposttrain.inference import TransformersBackend,OpenAIBackend
    from agentposttrain.runtime import RuntimeConfig,run_episode
    config=json.loads((ROOT/'configs/day5.json').read_text(encoding='utf-8'))
    output.mkdir(parents=True,exist_ok=False)
    write(output/'config.json',config)
    record={'status':'running','started_at':now(),'split':split,'limit':limit,
            'data_origin':'original_synthetic_scripted_tasks; new real model responses',
            'training_performed':False,'vllm_served':False,'arms':{},'model_inference_performed':False,
            'backend_kind':backend_kind,'retrieval_only':only_retrieval,
            'remote_weights_verified':False if backend_kind=='http' else None}
    record['effective_selection']={'split':split,'limit':limit,
        'policy':'all_tasks_in_split_once_per_arm' if not limit else 'first_task_per_family_then_source_order',
        'formal_test_protocol':split=='test' and limit==0}
    write(output/'run.json',record)
    try:
        paths={key:ROOT/'artifacts/models'/key for key in (('bge',) if only_retrieval else ('qwen','bge'))}
        manifests={key:ROOT/'data/manifests'/('day5_'+key+'.json') for key in paths}
        record['assets']={key:verify_model(paths[key],manifests[key]) for key in paths}
        encoder=BGEEncoder(paths['bge'],manifests['bge'],device='cuda')
        retriever=ToolRetriever(encoder)
        record['bge_backend']=encoder.metadata()
        encoder.torch.cuda.reset_peak_memory_stats()
        write(output/'retrieval_index.json',retriever.export())
        retrieval_rows=[]
        for identity,query,expected in RETRIEVAL_QUERIES:
            ranked=retriever.search(query,config['retrieval_top_k'])
            actual=[r['tool_id'] for r in ranked]
            retrieval_rows.append({'id':identity,'query':query,'expected':expected,'ranked':ranked,
                                   'query_vector':list(retriever.last_query_vector),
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
            if limit:
                # Development coverage starts with one task per family, then
                # fills in source order; selection never depends on outcomes.
                first={}
                for task in tasks: first.setdefault(task['scenario_family'],task)
                selected=list(first.values())
                selected.extend(t for t in tasks if t not in selected)
                tasks=selected[:limit]
            record['task_source_sha256']=expected
            record['task_ids']=[t['task_id'] for t in tasks]
            backend=TransformersBackend(paths['qwen'],manifests['qwen'],
                                        max_new_tokens=config['max_new_tokens'],
                                        max_context_tokens=config['max_context_tokens'],seed=config['seed']) if backend_kind=='transformers' else OpenAIBackend(
                                            base_url,config['model_id'],api_key_env=api_key_env,max_new_tokens=config['max_new_tokens'])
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
                    if backend_kind=='transformers' and not backend.metadata()['loaded']:
                        raise RuntimeError('Qwen backend failed to load; see preserved episode/backend error')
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
                         'timing_scope':'sequential local requests including runtime overhead; first episode of first arm includes cold Qwen load; not server throughput or TTFT'}
                record['arms'][arm['name']]=summary
                write(output/'run.json',record)
            if backend_kind=='transformers' and not any(c.get('usage',{}).get('completion_tokens',0)>0 for c in backend.calls if c.get('usage')):
                raise RuntimeError('no actual Qwen generation completed')
            record['qwen_backend']=backend.metadata()
            record['qwen_assets_unchanged']=verify_model(paths['qwen'],manifests['qwen'])==record['assets']['qwen']
            if not record['qwen_assets_unchanged']: raise ValueError('Qwen assets changed during inference')
        record['bge_assets_unchanged']=verify_model(paths['bge'],manifests['bge'])==record['assets']['bge']
        if not record['bge_assets_unchanged']: raise ValueError('BGE assets changed during inference')
        encoder.torch.cuda.synchronize()
        record['cuda_memory']={'device':encoder.torch.cuda.get_device_name(0),
            'peak_allocated_bytes':encoder.torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':encoder.torch.cuda.max_memory_reserved(),
            'scope':'PyTorch allocator peak after BGE indexing, with resident '+
                    ('BGE only' if only_retrieval else 'BGE and Qwen')+'; not total system GPU usage'}
        write_results(output,record)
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
    parser.add_argument('--backend',choices=['transformers','http'],default='transformers')
    parser.add_argument('--base-url',help='Explicit OpenAI-compatible endpoint; HTTPS or literal loopback HTTP.')
    parser.add_argument('--api-key-env',help='Environment variable name only; never pass the actual credential.')
    args=parser.parse_args()
    if args.output.exists() or not 0<=args.limit<=12: parser.error('new output path and limit 0..12 required')
    if (args.backend=='http') != bool(args.base_url):parser.error('--base-url is required only with --backend http')
    if args.api_key_env and args.backend!='http':parser.error('--api-key-env requires --backend http')
    try:
        record=run(args.output,args.split,args.limit,args.retrieval_only,args.backend,args.base_url,args.api_key_env)
        print(json.dumps({'status':record['status'],'record':str(args.output/'run.json')}));return 0
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);return 1

if __name__=='__main__':raise SystemExit(main())
