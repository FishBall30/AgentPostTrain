"""Archive real checks/inference with source hashes, outputs and failure status."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from record_run import ROOT,ZONE,now,git,sources
from setup_day5 import write


def hashes(folder):
    return {p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-dirty',action='store_true')
    parser.add_argument('--checks-only',action='store_true')
    parser.add_argument('--split',choices=['train','validation','test'],default='test')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--timeout',type=int,default=3600)
    args=parser.parse_args()
    if not 30<=args.timeout<=14400 or not 0<=args.limit<=12:parser.error('invalid timeout/limit')
    dirty=bool(git('status','--porcelain=v1','--untracked-files=all'))
    if dirty and not args.allow_dirty:parser.error('commit source first, or use development --allow-dirty')
    run_id=datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-day5')
    folder=ROOT/'reports/runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    before=sources()
    write(folder/'source_manifest.json',{p:hashlib.sha256(b).hexdigest() for p,b in before.items()})
    if dirty:
        for name,data in before.items():
            path=folder/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    record={'schema_version':1,'is_template':False,'run_id':run_id,'started_at':now(),'status':'running',
            'code_commit':git('rev-parse','HEAD'),'working_tree_clean':not dirty,
            'source_snapshot_path':'source_snapshot' if dirty else None,'source_manifest_path':'source_manifest.json',
            'environment':{'python':platform.python_version(),'os':platform.platform(),
                           'packages':dict(sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions()))},
            'steps':[],'training_performed':False,'vllm_served':False,'model_inference_performed':False,
            'checks_only':args.checks_only,'evaluation_split':args.split,'limit':args.limit}
    write(folder/'run.json',record)
    def execute(name,command,expected_exit=0,timeout=None):
        step={'name':name,'command':command,'started_at':now(),'cwd':str(ROOT),
              'stdout_path':name+'.stdout.txt','stderr_path':name+'.stderr.txt','expected_exit':expected_exit}
        env=dict(os.environ);env['PYTHONUTF8']='1';env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
        with (folder/step['stdout_path']).open('xb') as out,(folder/step['stderr_path']).open('xb') as err:
            process=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,env=env,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
            try:step['exit_code']=process.wait(timeout=timeout or args.timeout)
            except subprocess.TimeoutExpired:
                step['exit_code']=124;err.write(b'\nDay5 recorder timeout; partial evidence preserved.\n');err.flush()
                if os.name=='nt':
                    step['process_tree_kill_exit_code']=subprocess.run(
                        ['taskkill','/PID',str(process.pid),'/T','/F'],stdout=err,stderr=err,timeout=30).returncode
                else:process.kill()
                process.wait(timeout=30)
        step['finished_at']=now();step['passed']=step['exit_code']==expected_exit
        if name=='tests':
            content=(folder/step['stderr_path']).read_text(encoding='utf-8',errors='replace')
            match=re.search(r'Ran (\d+) tests? in',content)
            step['tests_run']=int(match.group(1)) if match else 0
            step['passed'] &= step['tests_run']>0 and '\nOK' in content
        record['steps'].append(step);write(folder/'run.json',record)
        if not step['passed']:raise RuntimeError(name+' failed; logs preserved')
    try:
        execute('tests',[sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-v'],timeout=600)
        execute('day2_demo',[sys.executable,'scripts/demo_sandbox.py'],timeout=60)
        legacy=folder/'day3_regression'
        execute('day3_regression',[sys.executable,'scripts/run_day3.py','--output',str(legacy)],timeout=120)
        old=ROOT/'reports/runs/20261206T123429164852+0800-day3/dataset'
        old_record=json.loads((old.parent/'run.json').read_text(encoding='utf-8'))
        expected,actual=old_record['artifacts_sha256'],hashes(legacy)
        if hashes(old)!=expected:raise ValueError('historical Day3 artifact hashes changed')
        if set(expected)!=set(actual):raise ValueError('Day3 artifact set differs')
        bad=[p for p in expected if p!='summary.json' and expected[p]!=actual[p]]
        a=json.loads((old/'summary.json').read_text(encoding='utf-8'));b=json.loads((legacy/'summary.json').read_text(encoding='utf-8'))
        a.pop('source_sha256');declared=b.pop('source_sha256')
        current_sources={p:hashlib.sha256(data).hexdigest() for p,data in before.items()
                         if p.startswith(('src/','scripts/')) and p.endswith('.py')}
        if bad or a!=b or declared!=current_sources:raise ValueError('Day3 behavior/provenance changed')
        record['day3_regression']={'byte_identical_files':len(expected)-1,'summary_behavior_identical':True,
                                  'source_provenance_matches':True}
        execute('day4_preparation',[sys.executable,'scripts/run_day4.py','--output',str(folder/'day4_regression')],timeout=300)
        old4=ROOT/'reports/runs/20261207T122854613770+0800-day4/dataset'
        if hashes(old4)!=hashes(folder/'day4_regression'):raise ValueError('Day4 preparation changed')
        record['day4_regression']={'byte_identical_files':len(hashes(old4))}
        if platform.system()=='Windows':
            execute('vllm_platform_preflight',[sys.executable,'scripts/serve_day5.py'],expected_exit=3,timeout=30)
        if not args.checks_only:
            execute('inference',[sys.executable,'scripts/run_day5.py','--output',str(folder/'inference'),
                                 '--split',args.split,'--limit',str(args.limit)])
            result=json.loads((folder/'inference/run.json').read_text(encoding='utf-8'))
            record['model_inference_performed']=result['model_inference_performed']
            record['inference_summary']=result
        execute('scaffold',[sys.executable,'scripts/check_scaffold.py'],timeout=60)
        if sources()!=before:raise ValueError('source changed while recording')
        record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['source_unchanged_during_run']=sources()==before
    record['finished_at']=now()
    record['artifacts_sha256']={p:h for p,h in hashes(folder).items() if p not in {'run.json'} and not p.startswith('source_snapshot/')}
    write(folder/'run.json',record)
    print(json.dumps({'run_id':run_id,'status':record['status'],'tests':next((s.get('tests_run') for s in record['steps'] if s['name']=='tests'),None)}))
    return record['exit_code']

if __name__=='__main__':raise SystemExit(main())
