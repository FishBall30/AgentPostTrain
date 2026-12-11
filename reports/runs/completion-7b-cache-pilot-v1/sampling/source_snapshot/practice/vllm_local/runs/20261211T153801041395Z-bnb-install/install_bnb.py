"""Install the official vLLM out-of-tree BNB plugin into this private runtime."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import shutil
from prepare import ROOT,run,save,now,digest

def main():
    directory=ROOT/'runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-bnb-install')
    directory.mkdir(parents=True,exist_ok=False)
    code=Path(__file__);before=digest(code)
    shutil.copyfile(code,directory/code.name)
    shutil.copyfile(ROOT/'prepare.py',directory/'prepare.executed.py')
    lock=directory/'requirements.txt'
    lock.write_text('vllm-bnb-plugin==0.0.3 --hash=sha256:46d5ce93018ea8daf92bc15235f19a01078e1f4c16303f5946cc1575404c094c\nbitsandbytes==0.50.2 --hash=sha256:c697963c8fda3dcd0d7ebd9b5211ae4067feef7cd06e0350d4e816a434fe683d\n',encoding='utf-8')
    record={'status':'running','started_at':now(),'source_sha256':before,'steps':[],
        'official_plugin_docs':'https://docs.vllm.ai/en/stable/features/quantization/bnb/',
        'dependency_policy':'prior actual pip dry-run; only these two new packages; pip check afterwards',
        'gpu_used':False}
    shutil.copyfile(ROOT/'bnb-dry-run.json',directory/'prior-dry-run.json')
    py=ROOT/'runtime/python.exe'
    try:
        run([py,'-m','pip','install','--require-hashes','--no-deps','-r',lock,'--report',directory/'pip-install.json','--no-warn-script-location'],'install',record,directory)
        run([py,'-m','pip','check'],'pip-check',record,directory)
        run([py,'-m','pip','freeze','--all'],'freeze',record,directory)
        record.update(status='completed',exit_code=0)
    except Exception as exc:record.update(status='failed',exit_code=1,error=type(exc).__name__+': '+str(exc))
    record.update(finished_at=now(),source_unchanged=digest(code)==before)
    record['artifacts_sha256']={p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.name!='run.json'}
    save(directory/'run.json',record)
    print(json.dumps({'status':record['status'],'directory':str(directory)}))
    return record['exit_code']

if __name__=='__main__':raise SystemExit(main())
