from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,subprocess,time,sys
root=Path(__file__).resolve().parent
out=root/'controls-v4';out.mkdir(exist_ok=False)
files=['src/agentposttrain/dpo_allocator.py','src/agentposttrain/resource_profiles.py','scripts/train_completion_lf_dpo.py','tests/test_dpo_allocator.py','tests/test_resource_profiles.py']
hashfiles=lambda:{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
record={'started_at':datetime.now(timezone.utc).isoformat(),'source_before':hashfiles(),'scope':'CPU-only real HF Trainer/Accelerate cache order, seeded loader, 22-row two-epoch tail; original shape validator regression; no model benchmark','steps':[]}
for module in ['test_dpo_allocator','test_resource_profiles']:
 command=[sys.executable,'-B','-X','utf8','-m','unittest','discover','-s',str(root/'tests'),'-p',module+'.py','-v']
 t=time.perf_counter()
 with (out/(module+'.stdout.txt')).open('wb') as stdout,(out/(module+'.stderr.txt')).open('wb') as stderr:
  run=subprocess.run(command,stdout=stdout,stderr=stderr)
 record['steps'].append({'command':command,'exit_code':run.returncode,'seconds':time.perf_counter()-t})
record.update(source_after=hashfiles(),finished_at=datetime.now(timezone.utc).isoformat())
record.update(source_unchanged=record['source_before']==record['source_after'],status='completed' if all(s['exit_code']==0 for s in record['steps']) else 'failed')
record['artifacts_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
(out/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
print(json.dumps(record))

