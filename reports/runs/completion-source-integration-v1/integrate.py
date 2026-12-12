"""Apply the reviewed staged source only after old sampling is finalized."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

stage=Path(__file__).resolve().parent
root=stage.parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for name in ('completion-teacher-train-recovery-v3','completion-teacher-validation-v1'):
    run=json.loads((root/'reports/runs'/name/'run.json').read_text(encoding='utf8'))
    assert run['status']=='completed' and run['exit_code']==0 and run['source_unchanged'] is True
assert not subprocess.check_output(['git','status','--porcelain=v1'],cwd=root), 'archive prior actual data before merging'
record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),
        'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'scope':'reviewed local implementation integration; formal post-integration tests recorded separately', 'changes':{}}
folder=root/'reports/runs/completion-source-integration-v1';folder.mkdir(exist_ok=False)
for directory in ('src','scripts','tests','data','docs','requirements'):
    for source in (stage/directory).rglob('*'):
        if not source.is_file() or '__pycache__' in source.parts or source.suffix=='.pyc':continue
        name=source.relative_to(stage).as_posix();target=root/name
        before=sha(target) if target.is_file() else None
        after=sha(source)
        if before==after:continue
        if b'\r\n' in source.read_bytes() and source.suffix in ('.py','.json','.md','.txt'):
            raise ValueError('normalize intended source to Git LF before integration: '+name)
        record['changes'][name]={'before_sha256':before,'after_sha256':after}
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
for version in ('v1','v2'):
    shutil.copytree(stage/('controls-'+version),root/'reports/runs'/('completion-integration-controls-'+version))
shutil.copyfile(stage/'inputs.json',folder/'initial_staging_inputs.json')
shutil.copyfile(stage/'freeze_and_record_controls.py',folder/'freeze_and_record_controls.py')
shutil.copyfile(Path(__file__),folder/'integrate.py')
record.update(status='completed',finished_at=datetime.now(timezone.utc).isoformat())
(folder/'manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'changed_files':len(record['changes']),'manifest':str(folder/'manifest.json')}))
