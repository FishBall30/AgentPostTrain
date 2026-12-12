"""Wait for the owned training chain, then finish the frozen GPU comparisons.
No GPU work starts before a completed successful supervisor and source binding.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,subprocess,sys,time
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from agentposttrain.completion_evidence import source_identity,verify_source,write_json,now
from agentposttrain.model_assets import sha256
folder=root/'reports/runs/completion-agent-final-gpu-chain-v1';folder.mkdir(exist_ok=False)
identity=source_identity(root)
record={'status':'waiting','started_at':now(),**identity,'steps':[],
 'scope':'No inference until owned post-sft-chain-v3 supervisor completes; fixed four-model 200/24/12 and five frameworks, then selected adapter throughput; no retries or result filtering'}
write_json(folder/'run.json',record)
(folder/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
def invoke(command,label,require_run=None):
 if not verify_source(root,identity['source_manifest']):raise ValueError('source changed before GPU stage')
 step={'label':label,'command':command,'status':'running','started_at':now()};record['steps'].append(step);write_json(folder/'run.json',record)
 code=subprocess.call(command,cwd=root)
 step.update(status='completed' if code==0 else 'failed',actual_exit_code=code,finished_at=now())
 if require_run is not None:
  r=json.loads(require_run.read_text(encoding='utf8'));step['run_sha256']=sha256(require_run)
  if r.get('status')!='completed' or not r.get('source_unchanged'):raise ValueError('stage not actually completed and stable')
 write_json(folder/'run.json',record)
 if code:raise RuntimeError('actual child failed; downstream not launched')
try:
 supervisor=root/'artifacts/completion-detached-launches/post-sft-chain-v3/supervisor.json'
 while True:
  r=json.loads(supervisor.read_text(encoding='utf8'))
  if r['status'] not in ('running','starting'):
   if r['status']!='completed' or r['actual_process_exit_code']!=0:raise ValueError('upstream failed; no evaluation inference started')
   break
  time.sleep(20)
 parent=root/'reports/runs/completion-post-sft-chain-v3/run.json';r=json.loads(parent.read_text(encoding='utf8'))
 if r['status']!='completed' or r['exit_code']!=0 or not r['source_unchanged']:raise ValueError('training chain incomplete')
 record.update(status='running',upstream_run_sha256=sha256(parent),upstream_supervisor_sha256=sha256(supervisor));write_json(folder/'run.json',record)
 base='C:/Users/43441/AppData/Local/Python/pythoncore-3.14-64/python.exe'
 invoke([base,'-X','utf8',str(root/'artifacts/completion-detached-launches/final_evaluation_chain.py')],
        'fixed final evaluations',root/'reports/runs/completion-final-evaluation-chain-v1/run.json')
 invoke([base,'-X','utf8',str(root/'artifacts/completion-detached-launches/prepare_throughput.py')],'prepare selected adapter throughput')
 config_path=root/'artifacts/completion-detached-launches/trained-adapter-throughput-v1/config.json'
 config=json.loads(config_path.read_text(encoding='utf8'));record['throughput_config_sha256']=sha256(config_path)
 invoke(config['command'],'actual selected adapter throughput',root/'reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json')
 record.update(status='completed',exit_code=0)
except Exception as exc:
 record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc))
record.update(finished_at=now(),source_unchanged=verify_source(root,identity['source_manifest']))
if not record['source_unchanged']:record.update(status='failed',exit_code=1)
write_json(folder/'run.json',record)
print(json.dumps({'status':record['status'],'record':str(folder/'run.json')}),flush=True)
raise SystemExit(record['exit_code'])
