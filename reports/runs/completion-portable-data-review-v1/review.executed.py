from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json,subprocess,sys
ROOT=Path.cwd();STAGE=ROOT/'artifacts/completion-portable-data-work';OUT=ROOT/'reports/runs/completion-portable-data-review-v1';OUT.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((STAGE/'delivery_manifest.json').read_text(encoding='utf8'))
checks={};bindings={}
for name,value in m['integration_files'].items():
 actual=sha(STAGE/name);bindings[name]=actual;assert actual==value['sha256']
 if value['production_baseline_sha256'] is not None:assert sha(ROOT/name)==value['production_baseline_sha256']
checks['six_frozen_source_files_and_unchanged_production_baselines']=True
for name,h in m['evidence'].items():assert sha(STAGE/name)==h
checks['author_evidence_byte_bindings']=True
old=ast.parse((ROOT/'scripts/train_completion_sft.py').read_text(encoding='utf8'))
new=ast.parse((STAGE/'scripts/train_completion_sft.py').read_text(encoding='utf8'))
for name in ('build_config','build_lf_trainer','run_lf_exact'):
 select=lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 assert ast.dump(select(old))==ast.dump(select(new))
checks['three_training_functions_ast_unchanged']=True
relative='reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution'
clean_raw=subprocess.check_output(['git','show','8810d35f69f61008c06214ca3203741a6701c7e3:'+relative+'/run.json'])
assert (ROOT/relative/'run.json').read_bytes()==clean_raw
clean=json.loads(clean_raw)
for name in ('train.encoded.jsonl.gz','validation.encoded.jsonl.gz'):
 b=subprocess.check_output(['git','show','8810d35f69f61008c06214ca3203741a6701c7e3:'+relative+'/'+name])
 assert (ROOT/relative/name).read_bytes()==b and hashlib.sha256(b).hexdigest()==clean['artifacts_sha256'][name]
checks['original_clean_GitB_and_two_public_gzip_bytes']=True
actual=json.loads((STAGE/'actual-reconstruction-v1/run.json').read_text(encoding='utf8'))
assert actual['status']=='completed' and actual['logical_rows_and_order_equal'] and actual['source_unchanged']
directory=Path(actual['tokenized_binding']['directory'])
physical={p.relative_to(directory).as_posix():sha(p) for p in directory.rglob('*') if p.is_file()}
assert physical==clean['tokenized_sha256']==actual['tokenized_binding']['files_sha256'] and len(physical)==7
checks['actual_seven_reconstructed_physical_files_equal_GitB_original_manifest']=True
sys.path.insert(0,str(STAGE/'src'))
from agentposttrain.portable_sft_data import verify_profile_dataset_binding,verify_tokenized_directory,SFT_PROFILE_CONTRACT
binding=verify_tokenized_directory(clean,directory)
config={'tokenized_path':str(directory),'gradient_accumulation_steps':8}
profile={'profile_contract':SFT_PROFILE_CONTRACT,'config':config,'tokenized_binding':binding}
verify_profile_dataset_binding(profile,config,binding)
import copy
for label,change in [('old_profile',lambda p:p.update(profile_contract='lf-sft-resource-v2')),('relocated_path_mismatch',lambda p:p['config'].update(tokenized_path='other')),('physical_manifest_changed',lambda p:p['tokenized_binding']['files_sha256'].update({'dataset_dict.json':'0'*64}))]:
 p=copy.deepcopy(profile);change(p)
 try:verify_profile_dataset_binding(p,config,binding)
 except ValueError:checks[label+'_rejected']=True
 else:raise AssertionError(label)
assert 'torch' not in sys.modules
checks['no_torch_or_GPU_execution']=True
assert all(sha(STAGE/p)==h for p,h in bindings.items())
record={'status':'completed','finished_at':datetime.now(timezone.utc).isoformat(),'scope':'Owner read-only independent byte/AST and three negative-binding checks of another agent-authored portable component; no model, no GPU, no repetition of seven author tests','stage_manifest_sha256':sha(STAGE/'delivery_manifest.json'),'source_files_sha256':bindings,'checks':checks,'actual_reconstructed_files_sha256':physical,'original_clean_evidence_commit':'8810d35f69f61008c06214ca3203741a6701c7e3','production_unchanged':True,'stage_unchanged':True}
(OUT/'review.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
(OUT/'review.executed.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({'status':record['status'],'checks':len(checks),'path':str(OUT/'review.json')}))
