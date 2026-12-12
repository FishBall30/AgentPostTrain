from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from agentposttrain.completion_tasks import generate_tasks,digest
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
supervisor=root/'artifacts/completion-detached-launches/validation-v1'
wrapper=root/'reports/runs/completion-teacher-validation-v1'
run=read(wrapper/'run.json');supervised=read(supervisor/'supervisor.json')
assert run['status']=='completed' and run['source_unchanged'] is True and run['exit_code']==0
assert supervised['status']=='completed' and supervised['actual_process_exit_code']==0
sample=wrapper/'sampling';rows=[]
for p in sorted((sample/'episodes').glob('batch-*.jsonl.gz')):
    with gzip.open(p,'rt',encoding='utf8') as f:rows += [json.loads(line) for line in f if line.strip()]
tasks=[t for t in generate_tasks() if t['split']=='validation']
assert len(rows)==100 and [r['task_id'] for r in rows]==[t['task_id'] for t in tasks]
folder=root/'reports/runs/completion-teacher-validation-coverage-v1';folder.mkdir(exist_ok=False)
for p in supervisor.iterdir():
    if p.is_file():shutil.copyfile(p,folder/p.name)
shutil.copyfile(Path(__file__).parent/'supervise.py',folder/'supervise.py')
shutil.copyfile(Path(__file__),folder/'archive_validation.py')
record={'status':'completed','observed_at':datetime.now(timezone.utc).isoformat(),
        'task_count':100,'task_manifest_sha256':digest(tasks),'original_contract_successes':sum(r['evaluation']['success'] for r in rows),
        'scope':'all 100 unfiltered original-contract validation teacher candidates; not cleaned or selected-model evaluation',
        'wrapper_run_sha256':sha(wrapper/'run.json'),'sampling_run_sha256':sha(sample/'run.json')}
(folder/'coverage.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(record))
