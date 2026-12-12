"""Five fixed 15-tool framework arms on 26 validation tasks, not 200 test."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json,write_jsonl,metric
from agentposttrain.completion_tasks import generate_tasks,digest
from agentposttrain.completion_planner import CompletionToolRetriever,run_planned_episode,replay_planned
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.retrieval import BGEEncoder
from agentposttrain.model_assets import sha256
from agentposttrain.recorded_generation import recorded_batch
from run_completion_framework import verified_policy

ARMS=[{'name':'react_full','planner':False,'memory_mode':'full','retrieval':False},
      {'name':'plan_full','planner':True,'memory_mode':'full','retrieval':False},
      {'name':'plan_window','planner':True,'memory_mode':'window','retrieval':False},
      {'name':'plan_summary','planner':True,'memory_mode':'summary','retrieval':False},
      {'name':'plan_summary_bge','planner':True,'memory_mode':'summary','retrieval':True}]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--adapter-run',type=Path)
    parser.add_argument('--backend',choices=['hf','vllm'],default='hf')
    parser.add_argument('--endpoint',default='http://127.0.0.1:18732')
    parser.add_argument('--split',choices=['train','validation'],default='validation')
    parser.add_argument('--limit',type=int,default=26)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if not 1<=args.limit<=100:parser.error('bounded 1..100 framework tasks required')
    identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    tasks=[t for t in generate_tasks() if t['split']==args.split][:args.limit]
    write_jsonl(folder/'tasks.private.jsonl',tasks);write_json(folder/'arms.json',ARMS)
    record={'status':'running','started_at':now(),**identity,'scope':__doc__,'arms':{},
            'task_manifest_sha256':digest(tasks),'tasks_per_arm':len(tasks),'split':args.split,
            'selection_policy':f'first {len(tasks)} generated {args.split} tasks in fixed order; no filtering of failed tasks',
            'pretraining_freeze_evidence':'code_commit plus task_manifest_sha256; compare actual training start separately',
            'formal_configuration':args.split=='validation' and args.limit==26,
            'checkpoint_selection_allowed':False,'model_training_performed':False,
            'adapter_run_sha256':sha256(args.adapter_run) if args.adapter_run else None}
    write_json(folder/'run.json',record)
    try:
        encoder=BGEEncoder(ROOT/'artifacts/models/bge',ROOT/'data/manifests/day5_bge.json',device='cpu')
        retriever=CompletionToolRetriever(encoder);write_json(folder/'tool_index.json',retriever.export())
        record['retrieval']={'catalog_documents':54,'executable_tools':15,'discovery_only':39,'top_k':8,'encoder':encoder.metadata()}
        adapter=verified_policy(args.adapter_run) if args.adapter_run else None
        cls=LocalQuantizedModel if args.backend=='hf' else LocalVLLMModel
        kwargs={} if args.backend=='hf' else {'endpoint':args.endpoint}
        engine=cls(ROOT/'artifacts/models/qwen7b',ROOT/'data/manifests/completion_qwen7b.json',adapter_path=adapter,**kwargs)
        record['model']=engine.metadata()
        class RecordedEngine:
            def __init__(self):self.count=0
            def generate(self,messages,*,temperature,max_new_tokens):
                label=f'planner-model-{self.count:05d}';self.count+=1
                return recorded_batch(engine,messages,folder/'raw_model',label,
                                      temperature=temperature,max_new_tokens=max_new_tokens)
        wrapped=RecordedEngine()
        for arm in ARMS:
            target=folder/arm['name'];target.mkdir();rows=[]
            for index,task in enumerate(tasks):
                result=run_planned_episode(task,wrapped,planner=arm['planner'],memory_mode=arm['memory_mode'],
                    retriever=retriever if arm['retrieval'] else None,top_k=8,max_model_calls=20)
                if not replay_planned(task,result)['consistent']:
                    raise ValueError('plan/tool replay differs from actual recorded episode')
                write_json(target/(task['task_id']+'.json'),result);rows.append(result)
                print(arm['name'],index+1,len(tasks),result['evaluation']['success'],result['stop_reason'],flush=True)
            record['arms'][arm['name']]={'strict_pass_at_1':metric(sum(r['evaluation']['success'] for r in rows),len(tasks)),
                'actual_model_calls':sum(r['actual_model_calls'] for r in rows),'actual_tool_calls':sum(r['actual_tool_calls'] for r in rows),
                'input_tokens':sum(c['output']['input_tokens'] for r in rows for c in r['model_calls'] if 'output' in c),
                'output_tokens':sum(c['output']['output_tokens'] for r in rows for c in r['model_calls'] if 'output' in c),
                'actual_calls_with_extractive_summary':sum(r['actual_calls_with_extractive_summary'] for r in rows),
                'episodes_with_dropped_pairs':sum(r['evaluation']['dropped_pairs']>0 for r in rows),
                'actual_plan_revisions':sum(r['plan_revisions'] for r in rows),
                'complete_plan_episodes':sum(r['plan_execution_complete'] for r in rows),
                'replay_scope':'exact model prompts and sandbox; BGE selection replayed from archived ranking, not embeddings recomputed',
                'stop_reasons':dict(Counter(r['stop_reason'] for r in rows))}
            write_json(target/'summary.json',record['arms'][arm['name']]);write_json(folder/'run.json',record)
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest']);record['finished_at']=now()
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    record['artifacts_sha256']={p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file() and p!=folder/'run.json'}
    write_json(folder/'run.json',record);print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
