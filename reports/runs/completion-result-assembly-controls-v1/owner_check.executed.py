"""Owner checks and installs only the not-yet-executed ignored summary helper."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT/'artifacts/completion-result-assembly-review'
TARGET = ROOT/'artifacts/completion-detached-launches/assemble_agent_results.py'
OUT = ROOT/'reports/runs/completion-result-assembly-controls-v1'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


manifest_path = STAGE/'delivery_manifest.json'
if sha(manifest_path) != '12b3d1bcfbc679703b394f94db9aa42102caa3dc57ebc5f794d73d9ed51f67c6':
    raise ValueError('reviewed manifest changed')
manifest=json.loads(manifest_path.read_text(encoding='utf8'))
for name, expected in manifest['files_sha256'].items():
    if sha(STAGE/name)!=expected: raise ValueError('staging evidence changed')
for name, expected in manifest['writer_sources_sha256'].items():
    if sha(ROOT/name)!=expected: raise ValueError('producer schema source changed')
if sha(ROOT.parent/'portfolio_delivery/vllm_local/record_probe.py')!=manifest['external_throughput_writer_sha256']:
    raise ValueError('throughput writer changed')
if sha(TARGET)!=manifest['baseline_helper_sha256']:
    raise ValueError('existing helper has an unreviewed change')
spec=importlib.util.spec_from_file_location('candidate_summary',STAGE/'staging/assemble_agent_results.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
records=module.Records(ROOT)
matrix=records.read('data/manifests/completion_experiment_matrix.json')
clean,sft,prefs,arms=module.verify_existing_inputs(records,matrix)
if not records.unchanged(): raise ValueError('real existing input changed')
controls=json.loads((STAGE/'candidate-controls-v3/run.json').read_text(encoding='utf8'))
if controls['status']!='completed' or controls['exit_code']!=0 or not controls['source_unchanged']:
    raise ValueError('author CPU controls incomplete')
if len(controls['controls'])!=9 or not controls['controls']['schema_positive']['accepted']:
    raise ValueError('unexpected CPU control scope')
if any(v['accepted'] for k,v in controls['controls'].items() if k!='schema_positive'):
    raise ValueError('known metadata mutation still accepted')
OUT.mkdir(parents=True,exist_ok=False)
for path in STAGE.rglob('*'):
    if path.is_file() and '__pycache__' not in path.parts:
        destination=OUT/'author'/path.relative_to(STAGE)
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,destination)
shutil.copyfile(Path(__file__),OUT/'owner_check.executed.py')
TARGET.write_bytes((STAGE/'staging/assemble_agent_results.py').read_bytes())
if sha(TARGET)!=manifest['candidate_sha256']: raise ValueError('installed helper bytes differ')
receipt={'status':'completed','exit_code':0,'created_at':datetime.now(timezone.utc).isoformat(),
    'scope':'Owner stdlib manifest/source identity checks and actual existing clean/SFT/preferences lineage. Read-reviewed nine author synthetic-future-schema controls. Installed ignored summary helper only; no model, production source, actual final result assembly or GPU operation.',
    'manifest_sha256':sha(manifest_path),'installed_helper':TARGET.relative_to(ROOT).as_posix(),
    'installed_helper_sha256':sha(TARGET),'existing_real_inputs_sha256':records.inputs,
    'counts':{'clean_train':clean['train_examples'],'clean_validation':clean['validation_examples'],'sft_arms':len(arms),'preference_rollouts':prefs['actual_rollouts']},
    'author_controls':9,'author_controls_reexecuted_by_owner':False,
    'limitations':['Future final model records have not been produced; writer-schema controls are synthetic. This summary helper verifies recorded links and counts, not independent full episode/HTTP replay.']}
(OUT/'owner_review.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
print(json.dumps(receipt,indent=2))
