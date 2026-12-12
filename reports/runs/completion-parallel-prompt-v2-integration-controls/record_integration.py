from pathlib import Path
import json
import os
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json
from agentposttrain.model_assets import sha256
folder=root/'reports/runs/completion-parallel-prompt-v2-integration-controls';folder.mkdir(exist_ok=False)
identity=source_identity(root)
record={'status':'running','started_at':now(),**identity,'steps':[],
        'scope':'CPU affected prompt/replay/union contracts; real CPU worker checks; no model inference or optimizer update'}
for name in identity['source_manifest']:
    target=folder/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((root/name).read_bytes())
write_json(folder/'run.json',record)
commands=[('parallel_replay',[sys.executable,'-X','utf8','-B','-m','unittest','discover','-s','tests','-p','test_parallel*.py','-v']),
          ('unified_clean',[sys.executable,'-X','utf8','-B','-m','unittest','discover','-s','tests','-p','test_unified_clean.py','-v']),
          ('parallel_process',[str(root/'.venv-day5/Scripts/python.exe'),'-X','utf8','-B','-m','unittest','discover','-s','tests/py314','-p','test_*.py','-v'])]
env=dict(os.environ);env.update(PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
for label,command in commands:
    with (folder/(label+'.stdout.txt')).open('xb') as out,(folder/(label+'.stderr.txt')).open('xb') as err:
        code=subprocess.call(command,cwd=root,env=env,stdout=out,stderr=err)
    record['steps'].append({'name':label,'command':command,'exit_code':code,
        'stdout_sha256':sha256(folder/(label+'.stdout.txt')),'stderr_sha256':sha256(folder/(label+'.stderr.txt'))});write_json(folder/'run.json',record)
    if code:break
record.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=now(),source_unchanged=verify_source(root,identity['source_manifest']))
write_json(folder/'run.json',record)
(folder/'record_integration.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({'status':record['status'],'run':str(folder/'run.json')}))
raise SystemExit(code)
