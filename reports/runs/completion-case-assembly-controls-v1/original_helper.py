"""Execute the predeclared three-case display rule after all formal scores exist."""
from pathlib import Path
import gzip,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
master=read(ROOT/'reports/runs/completion-agent-final-gpu-chain-v1/run.json')
if master['status']!='completed' or not master['source_unchanged']:raise ValueError('complete fixed comparison required')
policy=ROOT/'docs/experiments/completion-case-selection.md'
inputs={policy.relative_to(ROOT).as_posix():sha(policy)}
models={};locations={}
for name in ('base','sft','dpo','grpo'):
 folder=ROOT/f'reports/runs/completion-final-{name}-test-v1/sampling'
 run=read(folder/'run.json')
 if run['status']!='completed' or run['task_count']!=200:raise ValueError('all200 required')
 rows={};location={}
 for file in sorted((folder/'episodes').glob('*.jsonl.gz')):
  inputs[file.relative_to(ROOT).as_posix()]=sha(file)
  with gzip.open(file,'rt',encoding='utf8') as stream:
   for line in stream:
    row=json.loads(line);tid=row['task_id']
    if tid in rows:raise ValueError('duplicate evaluation task')
    rows[tid]=row;location[tid]=file.relative_to(ROOT).as_posix()
 if len(rows)!=200:raise ValueError('missing formal episode')
 models[name]=rows;locations[name]=location
base=ROOT/'reports/runs/completion-final-base-test-v1/sampling/tasks.private.jsonl'
inputs[base.relative_to(ROOT).as_posix()]=sha(base)
tasks=[json.loads(s) for s in base.read_text(encoding='utf8').splitlines()]
if any(set(m)!=set(models['base']) for m in models.values()):raise ValueError('model task membership differs')
categories=[('缺参澄清',{'missing_order','missing_target','missing_quantity','cancel_missing_order'}),('错误恢复',{'recovery'}),('剩余计划与改口',{'intent_switch','change_notify','cancel_notify'})]
cases=[]
for title,families in categories:
 candidates=[t for t in tasks if t['family'] in families]
 if not candidates:raise ValueError('predeclared category missing; do not replace from train')
 bad=[t for t in candidates if any(not m[t['task_id']]['evaluation']['success'] for m in models.values())]
 task=(bad or candidates)[0];tid=task['task_id']
 cases.append({'category':title,'task_id':tid,'family':task['family'],'visible':task['visible'],
  'selection':'first fixed-input-order task where at least one policy failed' if bad else 'no failure in category; first full-success example',
  'models':{name:{'source_path':locations[name][tid],'episode':m[tid]} for name,m in models.items()}})
out=ROOT/'reports/completion_three_cases.json'
if out.exists():raise ValueError('never replace completed case artifact')
out.write_text(json.dumps({'scope':'predeclared post-evaluation teaching subset, not causal evidence or main denominator','inputs_sha256':inputs,'cases':cases},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
lines=['# 三组冻结规则选择的真实对照','', '主结论以完整 200 test 为准。这三组按训练前固定规则选择：每类输入顺序中第一条任一策略失败的任务；没有失败才展示该类第一条全成功例。四个策略结果全部列出，不按提升挑案例。','']
for case in cases:
 lines += [f"## {case['category']}：{case['task_id']}",'',f"family={case['family']}；{case['selection']}",'','| 策略 | 严格成功 | 实际工具调用 | 模型回合 | 终止原因 | 原始记录 |','|---|---:|---:|---:|---|---|']
 for name,data in case['models'].items():
  e=data['episode']['evaluation'];path=data['source_path']
  lines.append(f"| {name} | {e['success']} | {e['actual_tool_calls']} | {e['model_turns']} | {e['stop_reason']} | [{Path(path).name}](../../{path}) |")
 lines += ['', '全部逐字模型输出、实际工具观察、状态和评分见 [对照 JSON](../../reports/completion_three_cases.json)。机制分析必须与这些记录一致，不能把同时改变的训练、数值路径和采样行为解释成单因素因果结论。','']
(ROOT/'docs/experiments/completion-three-cases.md').write_text('\n'.join(lines),encoding='utf8')
print(out)
