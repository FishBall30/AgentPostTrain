"""CPU controls for selecting only terminal cohorts, not raw/duplicate files."""
from datetime import datetime,timezone
from pathlib import Path
from copy import deepcopy
import gzip,hashlib,importlib.util,json,shutil,subprocess,tempfile,time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/runs/completion-case-assembly-controls-v1'
SOURCE=Path(__file__).with_name('assemble_three_cases_v2.py')
spec=importlib.util.spec_from_file_location('case_helper',SOURCE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
checks={};start=time.perf_counter()
folder=ROOT/'reports/runs/completion-teacher-validation-v1/sampling';run=module.read(folder/'run.json');inputs={}
rows,locations=module.load_cohorts(ROOT,folder,run,inputs)
if len(rows)!=100:raise ValueError('actual validation fixture differs')
checks['actual_completed_validation_cohorts']={'passed':True,'count':len(rows),'source_run_sha256':module.sha(folder/'run.json'),'cohort_files':len(inputs)}
all_count=0;all_ids=set()
for path in (folder/'episodes').glob('*.jsonl.gz'):
    with gzip.open(path,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line);all_count+=1;all_ids.add(row['task_id'])
if all_count<=len(all_ids):raise ValueError('broad-glob collision evidence not reproduced')
checks['broad_glob_is_not_primary_cohort']={'passed':True,'all_gzip_rows':all_count,'unique_task_ids':len(all_ids),
 'scope':'Read-only count demonstrates raw/terminal duplication; no test tasks or future model outputs loaded.'}
with tempfile.TemporaryDirectory(prefix='case_cohort_control_',dir=ROOT/'artifacts') as temp:
    base=Path(temp);data=base/'data';(data/'episodes').mkdir(parents=True)
    row=next(iter(rows.values()))
    def put(name,value):
        path=data/'episodes'/name
        with gzip.open(path,'wt',encoding='utf8') as stream:stream.write(json.dumps(value)+'\n')
        return path
    cohort=put('batch-00000.jsonl.gz',row)
    put('terminal-00000.jsonl.gz',row);put('raw-model-batch-00000.jsonl.gz',{'task_id':row['task_id'],'output':'raw output, not terminal'})
    meta={'task_count':1,'artifacts_sha256':{'episodes/batch-00000.jsonl.gz':module.sha(cohort)}}
    if len(module.load_cohorts(base,data,meta,{})[0])!=1:raise ValueError('terminal/raw duplicates were counted')
    checks['raw_and_terminal_not_counted_twice']={'passed':True}
    changed=deepcopy(meta);changed['artifacts_sha256']['episodes/batch-00000.jsonl.gz']='0'*64
    try:module.load_cohorts(base,data,changed,{})
    except ValueError:checks['producer_sha_mismatch_rejected']={'passed':True}
    else:raise ValueError('changed cohort accepted')
    duplicate=put('batch-00004.jsonl.gz',row);changed=deepcopy(meta)
    changed['artifacts_sha256']['episodes/batch-00004.jsonl.gz']=module.sha(duplicate);changed['task_count']=2
    try:module.load_cohorts(base,data,changed,{})
    except ValueError:checks['duplicate_primary_task_rejected']={'passed':True}
    else:raise ValueError('duplicate primary task accepted')
policy=ROOT/'docs/experiments/completion-case-selection.md'
blob=subprocess.check_output(['git','show',module.POLICY_COMMIT+':docs/experiments/completion-case-selection.md'],cwd=ROOT)
if blob!=policy.read_bytes():raise ValueError('predeclared policy bytes changed')
checks['predeclared_git_policy_unchanged']={'passed':True,'commit':module.POLICY_COMMIT,'sha256':module.sha(policy)}
method=ROOT/'reports/runs/completion-parallel-train-v1/completion-parallel-train-v1-execution/episodes/000.json'
method_run=module.read(method.parent.parent/'run.json')
if module.sha(method)!=method_run['artifacts_sha256']['episodes/000.json']:raise ValueError('method appendix bytes changed')
e=module.read(method)
if e['failure_code']!='FINAL_FIELDS' or e['batch']['tool_calls_executed_confirmed']!=3 or not isinstance(e['final']['facts'],list):raise ValueError('method appendix actual failure differs')
checks['actual_development_appendix']={'passed':True,'sha256':module.sha(method),'task_id':e['task_id'],'confirmed_tools':3}
shutil.copyfile(SOURCE,OUT/'candidate_helper.py');shutil.copyfile(Path(__file__),OUT/'controls.executed.py')
target=Path(__file__).with_name('assemble_three_cases.py')
if target.read_bytes()!=(OUT/'original_helper.py').read_bytes():raise ValueError('original ignored helper changed')
target.write_bytes(SOURCE.read_bytes())
record={'status':'completed','exit_code':0,'at':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.perf_counter()-start,
 'scope':'Seven CPU controls. Actual old validation cohort membership and train development appendix only; future test cases not selected, no actual final-case assembly/model/GPU run. Original broad-glob source retained; bug found by read-only inspection.',
 'checks':checks,'candidate_sha256':module.sha(target),'original_sha256':module.sha(OUT/'original_helper.py'),
 'installed_ignored_helper':target.relative_to(ROOT).as_posix(),'source_policy_unchanged':True}
(OUT/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
print(json.dumps(record,indent=2))
