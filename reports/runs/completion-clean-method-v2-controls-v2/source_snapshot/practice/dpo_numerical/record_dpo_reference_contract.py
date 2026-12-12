"""Capture raw output of the real tiny-model PEFT/TR L integration control."""
from datetime import datetime,timezone
import hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    output=ROOT/'runs'/('dpo-reference-recorded-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    output.mkdir(parents=True,exist_ok=False)
    before={n:sha(ROOT/n) for n in ('dpo_reference_contract.py','record_dpo_reference_contract.py','named_lora_checkpoint.py')}
    for name in before:(output/name).write_bytes((ROOT/name).read_bytes())
    command=[sys.executable,str(ROOT/'dpo_reference_contract.py'),'--output',str(output/'control')]
    record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'source_sha256':before,'argv':command}
    (output/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='-1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for key in list(env):
        if key.startswith(('OPENAI_','ANTHROPIC_')) or key in ('HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):env.pop(key,None)
    with (output/'stdout.txt').open('wb')as out,(output/'stderr.txt').open('wb')as err:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=out,stderr=err,timeout=240,check=False)
    numeric=json.loads((output/'control/run.json').read_text(encoding='utf-8'))
    unchanged=all(sha(ROOT/n)==h for n,h in before.items())
    record.update(exit_code=result.returncode,finished_at=datetime.now(timezone.utc).isoformat(),source_unchanged=unchanged,
                  status='completed' if result.returncode==0 and unchanged and numeric['status']=='completed' else 'failed')
    record['artifact_sha256']={p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file() and p!=output/'run.json'}
    (output/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':record['status'],'output':str(output),'cases':len(numeric['cases'])}))
    return 0 if record['status']=='completed' else 1

if __name__=='__main__':raise SystemExit(main())
