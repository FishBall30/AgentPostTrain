"""Capture original stdout/stderr for the independent DPO numerical check."""
from datetime import datetime,timezone
import hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    output=ROOT/'runs'/('dpo-tail-recorded-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    output.mkdir(parents=True,exist_ok=False)
    before={n:sha(ROOT/n)for n in ('dpo_tail_equivalence.py','record_dpo_tail_equivalence.py')}
    for name in before:(output/name).write_bytes((ROOT/name).read_bytes())
    command=[sys.executable,str(ROOT/'dpo_tail_equivalence.py'),'--output',str(output/'numerical')]
    record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'source_sha256':before,'argv':command}
    with (output/'stdout.txt').open('wb')as out,(output/'stderr.txt').open('wb')as err:
        process=subprocess.run(command,cwd=ROOT,stdout=out,stderr=err,timeout=180,check=False)
    record.update(exit_code=process.returncode,finished_at=datetime.now(timezone.utc).isoformat(),
        source_unchanged=all(sha(ROOT/n)==h for n,h in before.items()))
    numeric=json.loads((output/'numerical/run.json').read_text(encoding='utf-8'))
    record['status']='completed'if process.returncode==0 and record['source_unchanged']and numeric['status']=='completed'else'failed'
    record['artifacts_sha256']={p.relative_to(output).as_posix():sha(p)for p in output.rglob('*')if p.is_file()}
    (output/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':record['status'],'output':str(output),'cases':numeric['case_count'],'max_gradient_abs_error':numeric['max_gradient_abs_error']}))
    return 0 if record['status']=='completed'else 1

if __name__=='__main__':raise SystemExit(main())
