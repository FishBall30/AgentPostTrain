"""Actual fixed general-regression anchors; never model/epoch selection data."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.general_anchors import build_anchors,public_messages,grade
from agentposttrain.completion_tasks import digest
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json,write_jsonl,metric
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.local_vllm import LocalVLLMModel
from agentposttrain.model_assets import sha256
from agentposttrain.recorded_generation import recorded_batch
from run_completion_framework import verified_policy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--adapter-run',type=Path)
    parser.add_argument('--backend',choices=['hf','vllm'],default='hf')
    parser.add_argument('--endpoint',default='http://127.0.0.1:18732')
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args();identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    tasks=build_anchors();write_jsonl(folder/'anchors.with_answers.jsonl',tasks)
    record={'status':'running','started_at':now(),**identity,'scope':__doc__,
            'anchor_manifest_sha256':digest(tasks),'count':24,'temperature':0.,'max_new_tokens':96,
            'checkpoint_selection_allowed':False,'not_a_comprehensive_general_knowledge_benchmark':True,
            'adapter_run_sha256':sha256(args.adapter_run) if args.adapter_run else None}
    write_json(folder/'run.json',record);rows=[]
    try:
        adapter=verified_policy(args.adapter_run) if args.adapter_run else None
        cls=LocalQuantizedModel if args.backend=='hf' else LocalVLLMModel
        kwargs={} if args.backend=='hf' else {'endpoint':args.endpoint}
        engine=cls(ROOT/'artifacts/models/qwen7b',ROOT/'data/manifests/completion_qwen7b.json',adapter_path=adapter,**kwargs)
        record['model']=engine.metadata()
        for start in range(0,len(tasks),4):
            selected=tasks[start:start+4];messages=[public_messages(t) for t in selected]
            outputs=recorded_batch(engine,messages,folder/'raw_model',f'anchor-model-{start:03d}',
                                   temperature=0.,max_new_tokens=96)
            if len(outputs)!=len(selected):raise ValueError('anchor batch cardinality mismatch; do not silently drop tasks')
            batch=[{'anchor_id':t['anchor_id'],'category':t['category'],'messages':m,'model_output':out,
                    'evaluation':grade(t,out['text'],out['finish_reason'])} for t,m,out in zip(selected,messages,outputs)]
            write_jsonl(folder/f'batch-{start:02d}.jsonl',batch);rows.extend(batch)
        record.update(status='completed',exit_code=0,
            accuracy=metric(sum(r['evaluation']['correct'] for r in rows),len(tasks)),
            format_rate=metric(sum(r['evaluation']['valid_format'] for r in rows),len(tasks)),
            by_category={c:metric(sum(r['evaluation']['correct'] for r in rows if r['category']==c),6)
                         for c in sorted({t['category'] for t in tasks})})
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest']);record['finished_at']=now()
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    record['artifacts_sha256']={p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file() and p!=folder/'run.json'}
    write_json(folder/'run.json',record);print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
