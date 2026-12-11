"""Install a separate pinned Windows QLoRA environment; never edit Day5 env."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from agentposttrain.model_assets import sha256
TORCH="https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp313-cp313-win_amd64.whl"
TORCH_HASH="a980c9af25fbe3f5d8cf3880dd66628bcb45ad5aaf82ee380fd04f35d5e2e96b"

def now(): return datetime.now(timezone.utc).isoformat()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--torch-wheel',type=Path,required=True)
    parser.add_argument('--ca-bundle',type=Path,default=Path('C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt'))
    args=parser.parse_args()
    if sys.version_info[:2] != (3,13) or sys.platform != 'win32': parser.error('pinned Windows Python 3.13 required')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    env=ROOT/'artifacts/environments/completion-py313-training'; py=env/'Scripts/python.exe'
    record={'started_at':now(),'status':'running','environment':str(env),'steps':[],
            'source_sha256':sha256(Path(__file__)),'lock_sha256':sha256(ROOT/'requirements/completion-py313.lock.txt')}
    (folder/'setup_completion_py313.executed.py').write_bytes(Path(__file__).read_bytes())
    def save(): (folder/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    def execute(name,command):
        step={'name':name,'command':command,'started_at':now()};record['steps'].append(step);save()
        with (folder/(name+'.stdout.txt')).open('xb') as out,(folder/(name+'.stderr.txt')).open('xb') as err:
            process=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            try: step['exit_code']=process.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=err,stderr=err,timeout=30)
                process.wait(timeout=30);step['exit_code']=124
        step.update(finished_at=now(),stdout_sha256=sha256(folder/(name+'.stdout.txt')),stderr_sha256=sha256(folder/(name+'.stderr.txt')));save()
        if step['exit_code']:raise RuntimeError(name+' failed; preserve evidence')
    save()
    try:
        if env.exists():raise ValueError('environment already exists; do not overwrite')
        wheel=args.torch_wheel.resolve()
        if sha256(wheel)!=TORCH_HASH:raise ValueError('verified local CUDA wheel required')
        effective=(ROOT/'requirements/completion-py313.lock.txt').read_text(encoding='utf-8').replace(TORCH,wheel.as_uri())
        lock=folder/'install.lock.txt';lock.write_text(effective,encoding='utf-8',newline='\n')
        record['cached_cuda_wheel_sha256']=TORCH_HASH
        execute('venv',[sys.executable,'-m','venv',str(env)])
        execute('install',[str(py),'-m','pip','--isolated','install','--only-binary=:all:',
            '--index-url','https://pypi.org/simple','--cert',str(args.ca_bundle),
            '--require-hashes','-r',str(lock)])
        execute('pip_check',[str(py),'-m','pip','check'])
        execute('import_smoke',[str(py),'-X','utf8','-c',
            'import json,torch,transformers,peft,bitsandbytes,accelerate,trl,llamafactory; from datasets import Dataset; assert Dataset.from_dict({"probe":[1]})[0]["probe"]==1; import importlib.metadata as m; print(json.dumps({"torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,"bitsandbytes":bitsandbytes.__version__,"accelerate":accelerate.__version__,"trl":trl.__version__,"llamafactory":m.version("llamafactory"),"scope":"import only; no GPU model run"}))'])
        record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error_type=type(exc).__name__)
    record['finished_at']=now();save();print(json.dumps({'status':record['status'],'record':str(folder/'run.json')}))
    return record['exit_code']

if __name__=='__main__':raise SystemExit(main())
