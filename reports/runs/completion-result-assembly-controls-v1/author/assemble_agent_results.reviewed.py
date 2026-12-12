"""Assemble only completed formal result artifacts, never launch a model."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
inputs={}
def read(path,completed=False):
 p=Path(path);p=p if p.is_absolute() else ROOT/p
 data=p.read_bytes();inputs[p.relative_to(ROOT).as_posix()]=hashlib.sha256(data).hexdigest()
 value=json.loads(data)
 if completed and (value.get('status')!='completed' or not value.get('source_unchanged') or value.get('exit_code',0)!=0):
  raise ValueError('formal completed source-stable artifact required: '+str(p))
 return value
def inner(name):return f'reports/runs/{name}/{name}-execution/run.json'
def rel(path):return Path(path).relative_to(ROOT).as_posix()
def metric(value):return f"{value['numerator']}/{value['denominator']} ({100*value['value']:.2f}%)" if value['value'] is not None else 'undefined'
read('reports/runs/completion-agent-final-gpu-chain-v1/run.json',True)
clean=read(inner('completion-unified-clean-v2'),True)
sft=read('reports/runs/completion-sft-selection-v1/run.json',True)
dpo=read('reports/runs/completion-dpo-selection-v1/run.json',True)
prefs=read(inner('completion-preferences-n4-v1'),True)
grpo=read('reports/runs/completion-grpo-eight-steps-v1/run.json',True)
result={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),'scope':'Actual frozen local completion experiment; synthetic environment, single seed, local teacher/Judge and community Windows vLLM; no claim of human review or universal quality',
 'cleaning':{k:clean[k] for k in ['candidate_coverage','funnel','encoded_variant_rows','encoded_unique_candidate_episodes','train_examples','validation_examples','general_examples','general_conversation_fraction','general_supervised_token_fraction','general_unique_user_prompts','descriptive_cross_comparison']},
 'sft':{'selection':{k:sft[k] for k in ['selected_index','selected_training_run_sha256','selected_adapter_files_sha256','candidates','rule']},'arms':[]},
 'preferences':{k:prefs[k] for k in ['task_count','samples_per_task','temperature','actual_rollouts','group_outcomes','eligible_pairs','sft_run_sha256']},
 'dpo':{'selection':{k:dpo[k] for k in ['selected_index','selected_training_run_sha256','selected_adapter_files_sha256','candidates','validation_rollouts','rule']},'arms':[]},
 'grpo':{k:grpo[k] for k in ['optimizer_updates','sampled_actions','group_count','homogeneous_groups','parameters_changed','sft_run_sha256','selection','peak_allocated_bytes','peak_reserved_bytes']},'final_models':{}}
for family,selection in [('sft',sft),('dpo',dpo)]:
 for candidate in selection['candidates']:
  run=read(candidate['training_run'],True)
  result[family]['arms'].append({'run':rel(candidate['training_run']),**{k:run[k] for k in ['optimizer_updates','selected_validation_loss','input_counts','peak_allocated_bytes','peak_reserved_bytes']},'config':run.get('config',run.get('training_config')),'beta':run.get('beta')})
for name in ('base','sft','dpo','grpo'):
 prefix=f'completion-final-{name}'
 main=read(f'reports/runs/{prefix}-test-v1/sampling/run.json',True)
 summary=read(f'reports/runs/{prefix}-test-v1/sampling/summary.json')
 anchors=read(inner(prefix+'-anchors-v1'),True)
 nt=read(inner(prefix+'-no-tool-v1'),True)
 if main['task_count']!=200 or summary['overall']['episodes']!=200 or anchors['count']!=24 or nt['summary']['strict_success']['denominator']!=12:
  raise ValueError('incomplete frozen comparison denominator')
 result['final_models'][name]={'primary':summary,'anchors':{k:anchors[k] for k in ['accuracy','format_rate','by_category']},'no_tool':nt['summary'],
  'source_commit':main['code_commit'],'task_manifest_sha256':main['task_manifest_sha256'],'config':main['config'],'model':main['model']}
framework=read(inner('completion-five-frameworks-v1'),True)
if framework['tasks_per_arm']!=26 or len(framework['arms'])!=5 or any(a['strict_pass_at_1']['denominator']!=26 for a in framework['arms'].values()):raise ValueError('incomplete framework denominator')
result['framework']={k:framework[k] for k in ['tasks_per_arm','split','arms','retrieval','task_manifest_sha256']}
throughput=read('reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json',True)
if throughput['adapter_sha256']!=dpo['selected_adapter_files_sha256']:raise ValueError('throughput selected adapter mismatch')
result['throughput']={k:throughput[k] for k in ['startup_seconds','prefix_caching','quantization','dtype','adapter_sha256','environment','request_evidence_counts']}
result['throughput']['responses']=[{k:v for k,v in row.items() if k!='raw_responses'} for row in throughput['responses']]
result['inputs_sha256']=inputs
out=ROOT/'reports/completion_results.json'
if out.exists():raise ValueError('never overwrite assembled final results')
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(out)

