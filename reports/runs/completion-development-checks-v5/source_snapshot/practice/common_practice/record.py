"""Run exercises with raw streams, true timestamps, input hashes and failures."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

PACKAGE=Path(__file__).resolve().parent


def manifest():
    return {p.relative_to(PACKAGE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PACKAGE.rglob('*')) if p.is_file() and p.suffix in ('.py','.md')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--include-cuda',action='store_true',help='Also actually run CUDA FP32 and FP16 AMP; fails if unavailable')
    args=parser.parse_args()
    output=args.output.resolve()
    if output.is_relative_to(PACKAGE):raise ValueError('outputs must be outside the source package')
    output.mkdir(parents=True,exist_ok=False)
    initial=manifest()
    record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'steps':[],
            'python':sys.version,'platform':platform.platform(),'source_sha256':initial,
            'scope':'Day 1-2 reference implementations and synthetic training only',
            'user_unaided_practice_performed':False}
    identity=subprocess.run(['git','-C',str(PACKAGE),'rev-parse','HEAD'],capture_output=True,text=True)
    if identity.returncode==0:
        status=subprocess.run(['git','-C',str(PACKAGE),'status','--porcelain'],capture_output=True,text=True,check=True)
        record.update(git_commit=identity.stdout.strip(),working_tree_clean=not bool(status.stdout.strip()))
    else:
        record.update(git_commit=None,working_tree_clean=None,identity_note='standalone development package; source snapshot is the identity')
    (output/'source_manifest.json').write_text(json.dumps(initial,indent=2)+'\n',encoding='utf-8')
    # Preserve what was actually executed even before this standalone package is committed.
    for name in initial:
        target=output/'source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((PACKAGE/name).read_bytes())
    environment=os.environ.copy()
    environment.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(PACKAGE.parent))
    if args.include_cuda:environment['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    commands=[('tests',[sys.executable,'-m','unittest','discover','-s',str(PACKAGE/'tests'),'-v']),
              ('float32_training',[sys.executable,str(PACKAGE/'train.py'),'--output',str(output/'float32')]),
              ('cpu_bfloat16_training',[sys.executable,str(PACKAGE/'train.py'),'--output',str(output/'cpu-bfloat16'),'--amp'])]
    if args.include_cuda:
        commands.extend([
            ('cuda_float32_training',[sys.executable,str(PACKAGE/'train.py'),'--output',str(output/'cuda-float32'),'--device','cuda']),
            ('cuda_float16_training',[sys.executable,str(PACKAGE/'train.py'),'--output',str(output/'cuda-float16'),'--device','cuda','--amp'])])
        record['cuda_determinism_environment']={'CUBLAS_WORKSPACE_CONFIG':environment['CUBLAS_WORKSPACE_CONFIG']}
    start=time.perf_counter()
    try:
        for name,command in commands:
            step={'name':name,'command':command,'cwd':str(PACKAGE.parent),
                  'started_at':datetime.now(timezone.utc).isoformat(),'timeout_seconds':180}
            began=time.perf_counter()
            with (output/(name+'.stdout.txt')).open('wb') as stdout,(output/(name+'.stderr.txt')).open('wb') as stderr:
                try:
                    process=subprocess.run(command,cwd=PACKAGE.parent,env=environment,stdout=stdout,stderr=stderr,timeout=180)
                    step['exit_code']=process.returncode
                except subprocess.TimeoutExpired:
                    step.update(exit_code=None,timed_out=True)
            step.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-began)
            record['steps'].append(step)
            (output/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
            if step['exit_code']!=0:raise RuntimeError(name+' failed; original streams preserved')
        if manifest()!=initial:raise RuntimeError('source changed during the run')
        record.update(status='completed',exit_code=0,source_unchanged=True)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-start)
    record['artifact_sha256']={p.relative_to(output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(output.rglob('*')) if p.is_file() and p.name!='run.json'}
    (output/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k not in ('source_sha256','artifact_sha256')},indent=2))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
