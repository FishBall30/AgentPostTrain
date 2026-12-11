"""Capture raw CPU contract-test output and exact source hashes."""
from datetime import datetime,timezone
import json,os,re,subprocess,sys
from pathlib import Path
from prepare import ROOT,digest,save,now

def main():
    output=ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-contracts')
    output.mkdir(parents=True,exist_ok=False)
    files=['range_fetch.py','serve_probe.py','raw_api.py','serve_raw.py','test_ranges.py','test_adapter_dispatch.py','test_raw_api.py','record_tests.py']
    before={n:digest(ROOT/n) for n in files}
    for name in files:(output/name).write_bytes((ROOT/name).read_bytes())
    env=os.environ.copy();env.update(PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')
    command=[sys.executable,'-m','unittest','test_ranges','test_adapter_dispatch','test_raw_api','-v']
    record={'started_at':now(),'argv':command,'source_sha256':before,'scope':'CPU contract controls, not model accuracy'}
    with (output/'stdout.txt').open('wb') as out,(output/'stderr.txt').open('wb') as err:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=out,stderr=err,timeout=60,check=False)
    matches=re.findall(r'Ran (\d+) tests?',(output/'stderr.txt').read_text(encoding='utf-8'))
    count=int(matches[-1]) if matches else 0
    unchanged=all(digest(ROOT/name)==value for name,value in before.items())
    record.update(finished_at=now(),exit_code=result.returncode,tests=count,source_unchanged=unchanged,
        status='completed' if result.returncode==0 and count==15 and unchanged else 'failed')
    record['artifact_sha256']={p.name:digest(p) for p in output.iterdir() if p.is_file()}
    save(output/'run.json',record);print(json.dumps({'status':record['status'],'tests':count,'output':str(output)}))
    return 0 if record['status']=='completed' else 1

if __name__=='__main__':raise SystemExit(main())
