"""Archive one real bounded pipeline job and its untouched stdout/stderr."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json
from agentposttrain.model_assets import sha256

SCRIPTS=('clean_completion.py','profile_completion_sft.py','train_completion_sft.py','sample_preferences.py',
         'train_completion_dpo.py','train_completion_lf_dpo.py','train_completion_grpo.py','run_completion_framework.py',
         'run_completion_planner.py','evaluate_completion_anchors.py','select_completion_model.py')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--script',choices=SCRIPTS,required=True)
    parser.add_argument('--output',type=Path,required=True,help='Fresh actual job folder; sibling -invocation stores recorder receipt')
    parser.add_argument('--timeout',type=int,default=14400)
    parser.add_argument('--allow-dirty',action='store_true')
    parser.add_argument('job_args',nargs=argparse.REMAINDER)
    args=parser.parse_args();extra=args.job_args[1:] if args.job_args[:1]==['--'] else args.job_args
    if not 30<=args.timeout<=86400:parser.error('bounded timeout required')
    if any(x=='--output' or x.startswith('--output=') or x=='--allow-dirty' for x in extra):
        parser.error('recorder owns output and child development-state flag')
    target=args.output.resolve();receipt=target.with_name(target.name+'-invocation')
    if target.exists() or receipt.exists():parser.error('fresh job and invocation directories required')
    identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    receipt.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-X','utf8',str(ROOT/'scripts'/args.script),'--output',str(target),'--allow-dirty',*extra]
    record={'status':'running','started_at':now(),**identity,'command':command,'cwd':str(ROOT),
            'timeout_seconds':args.timeout,'script_sha256':sha256(ROOT/'scripts'/args.script),
            'recorder_sha256':sha256(Path(__file__)),'job_directory':str(target)}
    write_json(receipt/'run.json',record);write_json(receipt/'source_manifest.json',identity['source_manifest'])
    env=dict(os.environ);env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true')
    for key in list(env):
        if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
            env.pop(key,None)
    try:
        with (receipt/'stdout.txt').open('xb') as out,(receipt/'stderr.txt').open('xb') as err:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            record['owned_pid']=process.pid;write_json(receipt/'run.json',record)
            try:code=process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                cleanup=subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=30)
                (receipt/'timeout_cleanup.stdout.txt').write_bytes(cleanup.stdout);(receipt/'timeout_cleanup.stderr.txt').write_bytes(cleanup.stderr)
                process.wait(timeout=30);code=124;record['timed_out']=True
        record['process_exit_code']=code
        if code:raise RuntimeError('actual job failed; original outputs and any partial checkpoints retained')
        child=json.loads((target/'run.json').read_text(encoding='utf-8'))
        if child.get('status')!='completed' or child.get('exit_code')!=0 or not child.get('source_unchanged'):
            raise ValueError('child did not record a completed unchanged-source experiment')
        record.update(status='completed',exit_code=0,job_run_sha256=sha256(target/'run.json'))
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc))
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest']);record['finished_at']=now()
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    record['artifacts_sha256']={p.relative_to(receipt).as_posix():sha256(p) for p in receipt.rglob('*') if p.is_file() and p!=receipt/'run.json'}
    write_json(receipt/'run.json',record);print({'status':record['status'],'path':str(receipt/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
