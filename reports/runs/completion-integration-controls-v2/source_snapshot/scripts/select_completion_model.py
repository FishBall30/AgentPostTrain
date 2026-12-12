"""Select completed models using the frozen validation rules, never test."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json,read_jsonl,aggregate
from agentposttrain.completion_tasks import digest
from agentposttrain.dialogue import replay_dialogue
from agentposttrain.model_assets import sha256
from agentposttrain.model_selection import choose_sft,choose_dpo


def verify_files(folder,expected):
    if type(expected) is not dict or not expected:raise ValueError('nonempty artifact hash manifest required')
    for name,value in expected.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('artifact path escapes recorded directory')
        if sha256(folder/relative)!=value:raise ValueError('recorded artifact changed')


def training_run(path):
    row=json.loads(path.read_text(encoding='utf-8'))
    adapter=Path(row['adapter_directory']);verify_files(adapter,row['checkpoint_files_sha256'])
    weights={name:sha256(adapter/name) for name in ('adapter_config.json','adapter_model.safetensors')}
    state=json.loads((path.parent/'trainer_state.json').read_text(encoding='utf-8'))
    if (state['global_step']!=row['optimizer_updates'] or state['best_metric']!=row['selected_validation_loss']
            or state['best_model_checkpoint']!=row['selected_checkpoint']):
        raise ValueError('reported model selection differs from actual trainer state')
    losses=[entry['eval_loss'] for entry in state['log_history'] if 'eval_loss' in entry]
    if not losses or min(losses)!=row['selected_validation_loss']:raise ValueError('selected checkpoint is not minimum actual validation loss')
    return row,weights


def validation_run(folder,weights):
    run=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    if run.get('status')!='completed' or run.get('exit_code')!=0 or run.get('source_unchanged') is not True:
        raise ValueError('completed immutable actual validation rollout required')
    config=run['config']
    if (config['split']!='validation' or config['offset']!=0 or config['limit'] not in (0,100)
            or config['temperature']!=0 or config['memory_mode']!='full' or config['max_new_tokens']!=256
            or config['batch_size']!=4 or config['backend']!='vllm' or run['task_count']!=100):
        raise ValueError('requires exact full validation budget; never use test or a subset')
    verify_files(folder,run['artifacts_sha256'])
    tasks=read_jsonl(folder/'tasks.private.jsonl')
    frozen=json.loads((ROOT/'data/manifests/completion_protocol.json').read_text(encoding='utf-8'))
    if len(tasks)!=100 or digest(tasks)!=frozen['tasks']['validation']['sha256'] or digest(tasks)!=run['task_manifest_sha256']:
        raise ValueError('frozen validation task identity differs')
    rows=[r for path in sorted((folder/'episodes').glob('batch-*.jsonl.gz')) for r in read_jsonl(path)]
    if len(rows)!=100:raise ValueError('all failed/successful validation episodes must remain')
    for task,row in zip(tasks,rows):
        if task['split']!='validation' or task['task_id']!=row['task_id'] or not replay_dialogue(task,row)['consistent']:
            raise ValueError('validation record does not replay against exact actual task')
    metrics=aggregate(rows);reported=json.loads((folder/'summary.json').read_text(encoding='utf-8'))['overall']
    if digest(metrics)!=digest(reported):raise ValueError('validation aggregate differs from actual replayable rows')
    model=run['model'];server=model['server_identity']
    if model['adapter_files_sha256']!=weights or server['adapter_files_sha256']!=weights:
        raise ValueError('evaluation used another adapter')
    if server['prefix_caching'] is not True:raise ValueError('frozen prefix cache configuration differs')
    server_protocol={k:v for k,v in server.items() if k not in ('status','identity_sha256','adapter_files_sha256')}
    protocol={'server':server_protocol,'seed':config['seed'],'max_context':config['max_context'],
              'max_new_tokens':config['max_new_tokens'],'batch_size':config['batch_size'],'memory_mode':config['memory_mode']}
    return {'split':'validation','task_count':100,'strict_pass_at_1':metrics['strict_pass_at_1'],
            'temperature':config['temperature'],'memory_mode':config['memory_mode'],
            'task_manifest_sha256':digest(tasks),'inference_protocol_sha256':digest(protocol),
            'actual_model_turns':metrics['actual_model_turns'],'actual_tool_calls':metrics['actual_tool_calls'],
            'run_sha256':sha256(folder/'run.json')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['sft','dpo'],required=True)
    parser.add_argument('--run',type=Path,action='append',required=True,help='Actual training run.json, in evaluation-run order')
    parser.add_argument('--evaluation-run',type=Path,action='append',default=[],help='DPO only: corresponding full validation sampling directory')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if len(args.run)!=(4 if args.stage=='sft' else 2) or len(args.evaluation_run)!=(0 if args.stage=='sft' else 2):
        parser.error('exact predeclared model grid and validation inputs required')
    identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    record={'status':'running','started_at':now(),**identity,'stage':args.stage,'training_performed':False,
            'test_or_anchor_selection':False,'scope':__doc__}
    write_json(folder/'run.json',record)
    try:
        loaded=[training_run(path) for path in args.run];runs=[r for r,w in loaded]
        evaluations=[validation_run(path,w) for path,(r,w) in zip(args.evaluation_run,loaded)]
        index=choose_sft(runs) if args.stage=='sft' else choose_dpo(runs,evaluations)
        record.update(status='completed',exit_code=0,selected_index=index,
            selected_training_run=str(args.run[index].resolve()),selected_training_run_sha256=sha256(args.run[index]),
            selected_adapter_files_sha256=loaded[index][1],
            candidates=[{'training_run':str(path.resolve()),'run_sha256':sha256(path),
                'selected_validation_loss':row['selected_validation_loss'],'beta':row.get('beta'),
                'rank':row.get('config',{}).get('lora_rank'),'learning_rate':row.get('config',{}).get('learning_rate')}
                for path,row in zip(args.run,runs)],validation_rollouts=evaluations,
            rule='minimum common validation causal loss; tie smaller rank then LR' if args.stage=='sft'
                else 'maximum all-100 validation strict successes; tie beta 0.1; never compare DPO losses across beta')
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest']);record['finished_at']=now()
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    write_json(folder/'run.json',record);print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
