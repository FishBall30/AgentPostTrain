"""Execute formal preprocessing in a fresh clone/environment and compare development bytes."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from record_run import ROOT, ZONE, now, git
from record_day3 import write, hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-commit',required=True)
    parser.add_argument('--reference-run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--ca-bundle',required=True,type=Path)
    args=parser.parse_args()
    reference=json.loads(args.reference_run.read_text(encoding='utf-8'))
    ref_tests=next((s.get('tests_run',0) for s in reference.get('steps',[]) if s.get('name')=='tests'),0)
    if (not re.fullmatch('[0-9a-f]{40}',args.code_commit) or reference.get('status')!='completed'
            or reference.get('exit_code')!=0 or reference.get('source_unchanged_during_run') is not True
            or not reference.get('outputs',{}).get('dataset') or ref_tests<=0):
        parser.error('require successful unchanged-source reference and full source commit')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    clone=ROOT/'artifacts'/datetime.now(ZONE).strftime('day4-clone-%Y%m%dT%H%M%S%f')
    record={'schema_version':1,'started_at':now(),'status':'running','code_commit':args.code_commit,
        'reference_run':reference['run_id'],'reference_role':'development artifact comparison only',
        'clone_path':str(clone),'orchestrator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'steps':[],'fresh_environment':False,'fresh_tokenizer_assets':False}
    write(folder/'run.json',record)
    def execute(name,command,cwd):
        step={'name':name,'command':command,'cwd':str(cwd),'started_at':now()}
        with (folder/(name+'.stdout.txt')).open('xb') as out,(folder/(name+'.stderr.txt')).open('xb') as err:
            try:step['exit_code']=subprocess.run(command,cwd=cwd,stdout=out,stderr=err,timeout=1800).returncode
            except subprocess.TimeoutExpired:step['exit_code']=124;err.write(b'\nclone step timeout.\n')
        step['finished_at']=now();record['steps'].append(step);write(folder/'run.json',record)
        if step['exit_code']:raise RuntimeError(name+' failed; raw output preserved')
    try:
        clone.parent.mkdir(parents=True,exist_ok=True)
        execute('clone',['git','clone','--no-checkout',git('remote','get-url','origin'),str(clone)],ROOT)
        execute('checkout',['git','checkout','--detach',args.code_commit],clone)
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=clone,text=True).strip()!=args.code_commit:
            raise ValueError('clone HEAD identity mismatch')
        execute('venv',[sys.executable,'-m','venv',str(clone/'.venv')],clone)
        python=str(clone/'.venv/Scripts/python.exe');ca=['--ca-bundle',str(args.ca_bundle.resolve())]
        execute('environment',[python,'scripts/setup_day4.py','--output',str(folder/'environment'),*ca],clone)
        record['fresh_environment']=True
        if (clone/'artifacts/tokenizers/qwen2.5-1.5b-instruct').exists():raise ValueError('tokenizer unexpectedly preexists')
        execute('tokenizer',[python,'scripts/fetch_tokenizer.py','--output',str(folder/'tokenizer'),*ca],clone)
        record['fresh_tokenizer_assets']=True
        before=subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=clone)
        (folder/'before_formal_git_status.txt').write_bytes(before)
        record['clean_before_formal_run']=not bool(before.strip())
        if before.strip():raise ValueError('clone not clean before formal run')
        prior=set((clone/'reports/runs').glob('*day4'));formal_dir=None
        try:execute('formal_run',[python,'scripts/record_day4.py'],clone)
        finally:
            fresh=set((clone/'reports/runs').glob('*day4'))-prior
            if len(fresh)==1:
                formal_dir=fresh.pop();copy=ROOT/'reports/runs'/formal_dir.name
                shutil.copytree(formal_dir,copy)
                record['formal_run']=formal_dir.name
                record['formal_copy_identical']=hashes(formal_dir)==hashes(copy)
                if not record['formal_copy_identical']:raise ValueError('formal report copy differs')
        if formal_dir is None:raise ValueError('missing unique formal run')
        formal=json.loads((formal_dir/'run.json').read_text(encoding='utf-8'))
        test=next(s for s in formal['steps'] if s['name']=='tests')
        if (formal['status']!='completed' or formal['exit_code']!=0 or formal['working_tree_clean'] is not True
                or formal['source_unchanged_during_run'] is not True or formal['code_commit']!=args.code_commit
                or test['tests_run']!=ref_tests):raise ValueError('formal identity or test count mismatch')
        record['tests_run']=test['tests_run']
        actual=hashes(formal_dir/'dataset');expected=reference['outputs']['dataset']['artifacts_sha256']
        mismatch=sorted(k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k))
        record['comparison']={'artifacts_compared':len(expected),'mismatches':mismatch,
                              'all_bytes_identical':not mismatch,'artifacts_sha256':actual}
        if mismatch or actual!=formal['outputs']['dataset']['artifacts_sha256']:
            raise ValueError('preparation outputs differ or changed after formal execution')
        legacy=Path(formal['day3_regression']['path'])
        shutil.copytree(clone/legacy,ROOT/legacy)
        record['legacy_copy_identical']=hashes(clone/legacy)==hashes(ROOT/legacy)
        if not record['legacy_copy_identical']:raise ValueError('legacy copy differs')
        tracked=subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=clone)
        extra=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=clone,text=True).splitlines()
        record['source_unchanged_after_formal_run']=not tracked.strip() and all(p.startswith('reports/runs/'+formal['run_id']+'/') for p in extra)
        record['after_run_note']='new untracked formal reports are expected; only source is unchanged'
        if not record['source_unchanged_after_formal_run']:raise ValueError('clone source changed')
        record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['finished_at']=now();write(folder/'run.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='comparison'},indent=2))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
