"""Run the frozen resource profile, four SFT arms and validation-only selector.

One GPU at a time. Every child has its own immutable stdout/stderr/manifest.
Any failure stops the chain; no success-only retry or discarded arm.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from agentposttrain.completion_evidence import source_identity,verify_source,write_json
from agentposttrain.model_assets import sha256

python=str(root/'artifacts/environments/completion-py313-training/Scripts/python.exe')
data='reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution'
profile='reports/runs/completion-sft-profile-v1'
folder=root/'reports/runs/completion-sft-grid-v1';folder.mkdir(exist_ok=False)
identity=source_identity(root)
record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),**identity,'steps':[],
        'scope':'actual fixed one-GPU sequential execution; selector consumes all four arms',
        'matrix_sha256':sha256(root/'data/manifests/completion_experiment_matrix.json')}
write_json(folder/'run.json',record)
(folder/'sft_grid.py').write_bytes(Path(__file__).read_bytes())
arms=[(rank,lr) for lr in ('0.0001','0.00002') for rank in (16,32)]
jobs=[('profile_completion_sft.py',profile,7200,['--data-run',data])]
training=[]
for rank,lr in arms:
    output=f'reports/runs/completion-sft-r{rank}-lr'+('1e4' if lr=='0.0001' else '2e5')+'-v1'
    training.append(output+'/run.json')
    jobs.append(('train_completion_sft.py',output,14400,['--data-run',data,'--profile-run',profile+'/run.json',
        '--rank',str(rank),'--learning-rate',lr,'--epochs','2']))
selection=['--stage','sft']
for path in training:selection+=['--run',path]
jobs.append(('select_completion_model.py','reports/runs/completion-sft-selection-v1',300,selection))
try:
    for script,output,timeout,args in jobs:
        if not verify_source(root,identity['source_manifest']):raise ValueError('source changed before next scheduled arm')
        command=[python,'-X','utf8','scripts/record_completion_job.py','--script',script,'--output',output,
                 '--timeout',str(timeout),'--allow-dirty','--',*args]
        step={'script':script,'output':output,'command':command,'started_at':datetime.now(timezone.utc).isoformat(),'status':'running'}
        record['steps'].append(step);write_json(folder/'run.json',record)
        print(json.dumps({'starting':output,'script':script}),flush=True)
        code=subprocess.call(command,cwd=root)
        step.update(exit_code=code,finished_at=datetime.now(timezone.utc).isoformat(),status='completed' if code==0 else 'failed')
        write_json(folder/'run.json',record)
        if code:raise RuntimeError('child job failed; original attempt remains, all later arms stopped')
        child=json.loads((root/output/'run.json').read_text(encoding='utf8'))
        if child.get('status')!='completed' or child.get('source_unchanged') is not True:raise ValueError('unverified child completion')
        step['child_run_sha256']=sha256(root/output/'run.json');write_json(folder/'run.json',record)
    record.update(status='completed',exit_code=0)
except Exception as exc:
    record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc))
record.update(finished_at=datetime.now(timezone.utc).isoformat(),source_unchanged=verify_source(root,identity['source_manifest']))
if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed during fixed grid')
write_json(folder/'run.json',record)
print(json.dumps({'status':record['status'],'record':str(folder/'run.json')}),flush=True)
raise SystemExit(record['exit_code'])
