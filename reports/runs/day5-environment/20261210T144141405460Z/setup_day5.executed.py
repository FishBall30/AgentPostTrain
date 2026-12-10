"""Create an independent CUDA inference environment; preserve install evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'requirements/day5.lock.txt'
TORCH = 'https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp314-cp314-win_amd64.whl'
TORCH_HASH = 'd6c21797ff75271b4fbdd905e2d703be4ecea5ea5bbdde4d1c201e9c71bc411d'
SPEC = ['torch @ ' + TORCH + '#sha256=' + TORCH_HASH,
        'transformers==4.57.6', 'tokenizers==0.22.2', 'numpy==2.5.5',
        'safetensors==0.8.0', 'huggingface-hub==0.36.0', 'Jinja2==3.1.6']


def now(): return datetime.now(timezone.utc).isoformat()
def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolve-lock', action='store_true')
    parser.add_argument('--ca-bundle', type=Path, default=Path('C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if platform.system() != 'Windows' or sys.version_info[:2] != (3,14) or not args.ca_bundle.is_file():
        parser.error('requires Windows x64 Python 3.14 and an existing trusted CA bundle')
    folder = args.output or ROOT/'reports/runs/day5-environment'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'setup_day5.executed.py').write_bytes(Path(__file__).read_bytes())
    record = {'started_at':now(), 'status':'running', 'steps':[], 'python':sys.version,
              'purpose':'Qwen and BGE inference only; no training', 'tls_verification':True,
              'ca_sha256':hashlib.sha256(args.ca_bundle.read_bytes()).hexdigest()}
    def execute(name, command):
        step = {'name':name, 'command':command, 'started_at':now(), 'stdout':name+'.stdout.txt', 'stderr':name+'.stderr.txt'}
        with (folder/step['stdout']).open('xb') as out, (folder/step['stderr']).open('xb') as err:
            process=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
            try: step['exit_code'] = process.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                step['exit_code'] = 124
                if os.name=='nt':
                    step['process_tree_kill_exit_code']=subprocess.run(
                        ['taskkill','/PID',str(process.pid),'/T','/F'],stdout=err,stderr=err,timeout=30).returncode
                else:process.kill()
                process.wait(timeout=30)
        step['finished_at'] = now()
        record['steps'].append(step);write(folder/'run.json', record)
        if step['exit_code']: raise RuntimeError(name+' failed; logs preserved')
        return folder/step['stdout']
    try:
        venv = ROOT/'.venv-day5'
        if not venv.resolve().is_relative_to(ROOT.resolve()): raise ValueError('venv escapes checkout')
        py = venv/'Scripts/python.exe'
        if not py.exists():
            if venv.exists(): raise ValueError('incomplete environment; refusing overwrite')
            execute('venv',[sys.executable,'-m','venv',str(venv)])
        probe = 'import sys,json,importlib.metadata as m;print(json.dumps({"prefix":sys.prefix,"version":sys.version,"packages":dict(sorted((d.metadata["Name"],d.version) for d in m.distributions()))}))'
        record['before'] = json.loads(execute('before',[str(py),'-c',probe]).read_text(encoding='utf-8'))
        if Path(record['before']['prefix']).resolve()!=venv.resolve(): raise ValueError('wrong environment')
        pip = [str(py),'-m','pip','--isolated','install','--only-binary=:all:', '--index-url','https://pypi.org/simple','--cert',str(args.ca_bundle)]
        if args.resolve_lock:
            if LOCK.exists(): raise ValueError('lock already exists')
            report = folder/'resolver.json'
            local_wheel=ROOT/'artifacts/wheels/torch-2.11.0+cu128-cp314-cp314-win_amd64.whl'
            resolve_spec=list(SPEC)
            if local_wheel.exists():
                sys.path.insert(0,str(ROOT/'src'))
                from agentposttrain.model_assets import sha256
                if sha256(local_wheel)!=TORCH_HASH: raise ValueError('cached CUDA wheel hash mismatch')
                resolve_spec[0]='torch @ '+local_wheel.as_uri()+'#sha256='+TORCH_HASH
                record['cached_torch_wheel_sha256']=TORCH_HASH
            execute('resolve',pip+['--dry-run','--ignore-installed','--report',str(report),*resolve_spec])
            pins = []
            for item in json.loads(report.read_text(encoding='utf-8'))['install']:
                name,version = item['metadata']['name'],item['metadata']['version']
                info = item['download_info'];url = urlsplit(info['url']);sha = info['archive_info']['hashes']['sha256']
                cached_torch=(name.lower()=='torch' and local_wheel.exists() and info['url']==local_wheel.as_uri())
                if not cached_torch and (url.scheme!='https' or url.hostname not in {'files.pythonhosted.org','download.pytorch.org','download-r2.pytorch.org'} or not url.path.endswith('.whl')):
                    raise ValueError('unexpected package source')
                if name.lower()=='torch':
                    if sha!=TORCH_HASH: raise ValueError('wrong CUDA wheel')
                    pins.append('torch @ '+TORCH+' --hash=sha256:'+sha)
                else: pins.append(name+'=='+version+' --hash=sha256:'+sha)
            with LOCK.open('x',encoding='utf-8',newline='\n') as out:
                out.write('# Windows x64 CPython 3.14; pinned CUDA 12.8 inference environment.\n'+'\n'.join(sorted(pins,key=str.lower))+'\n')
        (folder/'day5.lock.executed.txt').write_bytes(LOCK.read_bytes())
        local_wheel=ROOT/'artifacts/wheels/torch-2.11.0+cu128-cp314-cp314-win_amd64.whl'
        install_lock=LOCK
        if local_wheel.exists():
            sys.path.insert(0,str(ROOT/'src'))
            from agentposttrain.model_assets import sha256
            if sha256(local_wheel)!=TORCH_HASH: raise ValueError('cached CUDA wheel hash mismatch')
            install_lock=folder/'install.lock.txt'
            install_lock.write_text(LOCK.read_text(encoding='utf-8').replace(TORCH,local_wheel.as_uri()),encoding='utf-8')
            record['cached_torch_wheel_sha256']=TORCH_HASH
        execute('install',pip+['--require-hashes','-r',str(install_lock)])
        execute('pip_check',[str(py),'-m','pip','check'])
        record['after'] = json.loads(execute('after',[str(py),'-c',probe]).read_text(encoding='utf-8'))
        cuda = 'import torch,json; assert torch.cuda.is_available(); a=torch.arange(16,device="cuda",dtype=torch.float32).reshape(4,4); b=a@a; torch.cuda.synchronize(); print(json.dumps({"torch":torch.__version__,"cuda":torch.version.cuda,"device":torch.cuda.get_device_name(0),"capability":torch.cuda.get_device_capability(0),"bf16":torch.cuda.is_bf16_supported(),"matmul":b.cpu().tolist()}))'
        record['cuda_probe'] = json.loads(execute('cuda_probe',[str(py),'-c',cuda]).read_text(encoding='utf-8'))
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['finished_at']=now();write(folder/'run.json',record)
    print(json.dumps({'status':record['status'],'record':str(folder/'run.json')}))
    return record['exit_code']

if __name__=='__main__': raise SystemExit(main())
