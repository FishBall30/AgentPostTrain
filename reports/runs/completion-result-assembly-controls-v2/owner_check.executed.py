"""Install one reviewed public-config-path correction in the ignored assembler."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[2]
STAGE=ROOT/'artifacts/completion-result-assembly-review'
TARGET=ROOT/'artifacts/completion-detached-launches/assemble_agent_results.py'
OUT=ROOT/'reports/runs/completion-result-assembly-controls-v2'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
manifest_path=STAGE/'delivery_manifest.json'
if sha(manifest_path)!='04ac8894df578f627b42f7d73df1b4db8a8616be90a878fab235ab55ec8e10d3':raise ValueError('manifest changed')
manifest=json.loads(manifest_path.read_text(encoding='utf8'))
for name,value in manifest['files_sha256'].items():
    if sha(STAGE/name)!=value:raise ValueError('staging changed')
before=TARGET.read_bytes();candidate=(STAGE/'staging/assemble_agent_results.py').read_bytes()
if sha(TARGET)!='8f52aa19e4162ddfb40494490d2191fa2cd7a27cb3bb5e794222c947df5e6550':raise ValueError('installed v3 changed')
old=b'artifacts/completion-detached-launches/trained-adapter-throughput-v1/config.json'
new=b'reports/runs/completion-agent-final-gpu-chain-v1/throughput_config.json'
if before.count(old)!=1 or before.replace(old,new)!=candidate:raise ValueError('not the exact single-path correction')
control=json.loads((STAGE/'candidate-controls-v4/run.json').read_text(encoding='utf8'))
if control['status']!='completed' or control['exit_code']!=0 or not control['source_unchanged']:raise ValueError('controls incomplete')
if len(control['controls'])!=9 or not control['controls']['schema_positive']['accepted'] or any(v['accepted'] for k,v in control['controls'].items() if k!='schema_positive'):raise ValueError('control scope differs')
OUT.mkdir(parents=True,exist_ok=False)
for name in ['delivery_manifest.json','delivery_manifest.v3.json','revision-v4.md','candidate-v4.diff','candidate-controls-v4/run.json','candidate-controls-v4/assemble_agent_results.py','candidate-controls-v4/candidate_controls.py']:
    destination=OUT/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(STAGE/name,destination)
shutil.copyfile(Path(__file__),OUT/'owner_check.executed.py')
TARGET.write_bytes(candidate)
receipt={'status':'completed','exit_code':0,'at':datetime.now(timezone.utc).isoformat(),
 'scope':'Owner byte-diff and manifest review of one public config path correction. Nine author synthetic-schema controls read; not repeated by owner. No actual final assembly/model/GPU/producer change.',
 'prior_helper_sha256':hashlib.sha256(before).hexdigest(),'installed_helper_sha256':sha(TARGET),'manifest_sha256':sha(manifest_path),
 'required_later_action':'After real GPU chain completes, copy original ignored throughput config bytes to reports/runs/completion-agent-final-gpu-chain-v1/throughput_config.json and verify against original master.throughput_config_sha256; never rewrite master or config.'}
(OUT/'owner_review.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps(receipt,indent=2))
