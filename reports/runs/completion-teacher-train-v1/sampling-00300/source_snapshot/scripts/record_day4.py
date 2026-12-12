"""Capture actual SFT preparation, legacy regression and source identity."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from record_run import ROOT, ZONE, now, git, sources
from record_day3 import write, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-dirty', action='store_true')
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 1800: parser.error('timeout must be in [1,1800] seconds')
    dirty = bool(git('status', '--porcelain=v1', '--untracked-files=all'))
    if dirty and not args.allow_dirty:
        parser.error('commit source first; development --allow-dirty archives the actual source')
    run_id = datetime.now(ZONE).strftime('%Y%m%dT%H%M%S%f+0800-day4')
    folder = ROOT / 'reports/runs' / run_id
    folder.mkdir(parents=True, exist_ok=False)
    before = sources()
    write(folder / 'source_manifest.json', {p: hashlib.sha256(b).hexdigest() for p,b in before.items()})
    if dirty:
        for name, data in before.items():
            path = folder / 'source_snapshot' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    record = {'schema_version':1, 'is_template':False, 'run_id':run_id, 'status':'running', 'started_at':now(),
        'code_commit':git('rev-parse','HEAD'), 'working_tree_clean':not dirty,
        'source_snapshot_path':'source_snapshot' if dirty else None, 'source_manifest_path':'source_manifest.json',
        'environment':{'python':platform.python_version(), 'os':platform.platform(),
                       'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}},
        'model_training_performed':False, 'model_inference_performed':False, 'steps':[], 'outputs':{}}
    write(folder / 'run.json',record)
    def execute(name,command):
        step={'name':name, 'command':command, 'cwd':str(ROOT), 'started_at':now(),
              'stdout_path':name+'.stdout.txt', 'stderr_path':name+'.stderr.txt'}
        with (folder/step['stdout_path']).open('xb') as out,(folder/step['stderr_path']).open('xb') as err:
            try: step['exit_code']=subprocess.run(command,cwd=ROOT,stdout=out,stderr=err,timeout=args.timeout).returncode
            except subprocess.TimeoutExpired:
                step['exit_code']=124;err.write(b'\nrecord_day4: step timeout.\n')
        step.update(finished_at=now(),passed=step['exit_code']==0)
        if name=='tests':
            match=re.search(r'Ran (\d+) tests? in',(folder/step['stderr_path']).read_text(encoding='utf-8',errors='replace'))
            step['tests_run']=int(match.group(1)) if match else 0
            step['passed'] &= step['tests_run'] > 0
        record['steps'].append(step);write(folder/'run.json',record)
        if not step['passed']:raise RuntimeError(name+' failed; original output preserved')
    try:
        execute('tests',[sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py','-v'])
        execute('day2_demo',[sys.executable,'scripts/demo_sandbox.py'])
        legacy=ROOT/'data/processed'/run_id/'day3-regression'
        execute('day3_regression',[sys.executable,'scripts/run_day3.py','--output',str(legacy)])
        old=ROOT/'reports/runs/20261206T123429164852+0800-day3'
        expected=json.loads((old/'run.json').read_text(encoding='utf-8'))['artifacts_sha256']
        actual=hashes(legacy)
        if (set(actual)!=set(expected) or
                hashlib.sha256((old/'dataset/summary.json').read_bytes()).hexdigest()!=expected['summary.json']):
            raise ValueError('historical baseline summary changed or artifact set differs')
        mismatch=[p for p in set(actual)|set(expected) if p!='summary.json' and actual.get(p)!=expected.get(p)]
        old_summary=json.loads((old/'dataset/summary.json').read_text(encoding='utf-8'))
        new_summary=json.loads((legacy/'summary.json').read_text(encoding='utf-8'))
        old_summary.pop('source_sha256');declared_sources=new_summary.pop('source_sha256')
        current_sources={p:hashlib.sha256(b).hexdigest() for p,b in before.items()
                         if p.startswith(('scripts/','src/')) and p.endswith('.py')}
        identical=not mismatch and old_summary==new_summary and declared_sources==current_sources
        record['day3_regression']={'exact_artifacts_compared':len(expected)-1, 'byte_mismatches':sorted(mismatch),
            'behavior_summary_identical':old_summary==new_summary, 'source_provenance_matches_current_code':declared_sources==current_sources,
            'allowed_summary_difference':'source_sha256 records newly added source files; all other summary fields must match',
            'passed':identical, 'path':legacy.relative_to(ROOT).as_posix(), 'artifacts_sha256':actual}
        if not identical:raise ValueError('Day 3 behavioral regression or provenance mismatch')
        output=folder/'dataset'
        execute('preparation',[sys.executable,'scripts/run_day4.py','--output',str(output)])
        record['outputs']={'dataset':{'path':output.relative_to(ROOT).as_posix(),'artifacts_sha256':hashes(output)}}
        summary=json.loads((output/'summary.json').read_text(encoding='utf-8'))
        record['input_sha256']=summary['input_sha256']
        record['tokenizer']=summary['tokenizer']
        execute('scaffold',[sys.executable,'scripts/check_scaffold.py'])
        if sources()!=before:raise ValueError('source changed during execution')
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        record.update(status='failed',exit_code=1,error={'type':type(exc).__name__,'message':str(exc)})
    record['source_unchanged_during_run']=sources()==before
    record['finished_at']=now();write(folder/'run.json',record)
    print(json.dumps({'run_id':run_id,'status':record['status'],'steps':record['steps']},ensure_ascii=False,indent=2))
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
