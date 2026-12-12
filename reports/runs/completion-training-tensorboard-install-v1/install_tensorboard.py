"""Install already verified local wheels into the isolated training environment."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
folder=root/'reports/runs/completion-training-tensorboard-install-v1';folder.mkdir(exist_ok=False)
python=root/'artifacts/environments/completion-py313-training/Scripts/python.exe'
lock=root/'requirements/completion-tensorboard.lock.txt'
wheels=root/'artifacts/completion-training-work/tensorboard-download-v1/wheels'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'steps':[],
        'lock_sha256':sha(lock),'wheels_sha256':{p.name:sha(p) for p in wheels.glob('*.whl')}}
def save():(folder/'run.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
save();(folder/'install_tensorboard.py').write_bytes(Path(__file__).read_bytes())
env=dict(os.environ);env.update(PYTHONUTF8='1')
steps=[('freeze_before',['-m','pip','freeze','--all']),('check_before',['-m','pip','check']),
       ('install',['-m','pip','--isolated','install','--no-deps','--no-index','--find-links',str(wheels),
                   '--require-hashes','-r',str(lock)]),
       ('check_after',['-m','pip','check']),('freeze_after',['-m','pip','freeze','--all'])]
for name,args in steps:
    command=[str(python),'-X','utf8',*args]
    with (folder/(name+'.stdout.txt')).open('xb') as out,(folder/(name+'.stderr.txt')).open('xb') as err:
        result=subprocess.run(command,cwd=root,env=env,stdout=out,stderr=err,timeout=300)
    record['steps'].append({'name':name,'command':command,'exit_code':result.returncode,
        'stdout_sha256':sha(folder/(name+'.stdout.txt')),'stderr_sha256':sha(folder/(name+'.stderr.txt'))});save()
    if result.returncode:
        record.update(status='failed',finished_at=datetime.now(timezone.utc).isoformat());save();raise SystemExit(result.returncode)
record.update(status='completed',finished_at=datetime.now(timezone.utc).isoformat());save()
print(json.dumps({'status':record['status'],'record':str(folder/'run.json')}))
