"""Apply the already-committed three-case display rule after formal evaluation."""
from pathlib import Path
import gzip
import hashlib
import json
import subprocess

ROOT=Path(__file__).resolve().parents[2]
POLICY_COMMIT='9b3bc20d02ac92d4079de94085e372c448129c0d'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def load_cohorts(root,folder,run,inputs):
    """Only complete ordered cohort files; raw/terminal files are distinct evidence."""
    root,folder=Path(root),Path(folder)
    rows={};locations={}
    for path in sorted((folder/'episodes').glob('batch-*.jsonl.gz')):
        relative=path.relative_to(folder).as_posix()
        expected=run['artifacts_sha256'][relative]
        if sha(path)!=expected:raise ValueError('producer-bound cohort bytes changed')
        inputs[path.relative_to(root).as_posix()]=expected
        with gzip.open(path,'rt',encoding='utf8') as stream:
            for line in stream:
                row=json.loads(line);tid=row['task_id']
                if tid in rows:raise ValueError('duplicate primary cohort task')
                if 'evaluation' not in row or 'events' not in row:raise ValueError('not a terminal episode record')
                rows[tid]=row;locations[tid]=path.relative_to(root).as_posix()
    if len(rows)!=run['task_count']:raise ValueError('incomplete terminal cohort coverage')
    return rows,locations


def main():
    assembled_path=ROOT/'reports/completion_results.json'
    assembled=read(assembled_path)
    for name,expected in assembled['inputs_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError('authenticated result input changed')
    master=read(ROOT/'reports/runs/completion-agent-final-gpu-chain-v1/run.json')
    if master['status']!='completed' or master['exit_code']!=0 or not master['source_unchanged']:
        raise ValueError('complete fixed comparison required')
    policy=ROOT/'docs/experiments/completion-case-selection.md'
    committed=subprocess.check_output(['git','show',POLICY_COMMIT+':docs/experiments/completion-case-selection.md'],cwd=ROOT)
    if policy.read_bytes()!=committed:raise ValueError('predeclared case policy changed')
    inputs={policy.relative_to(ROOT).as_posix():sha(policy),assembled_path.relative_to(ROOT).as_posix():sha(assembled_path)}
    models={};locations={}
    for name in ('base','sft','dpo','grpo'):
        folder=ROOT/f'reports/runs/completion-final-{name}-test-v1/sampling'
        path=folder/'run.json';relative=path.relative_to(ROOT).as_posix()
        if sha(path)!=assembled['inputs_sha256'][relative]:raise ValueError('run differs from authenticated summary')
        run=read(path);inputs[relative]=sha(path)
        if run['status']!='completed' or run['task_count']!=200:raise ValueError('all200 required')
        models[name],locations[name]=load_cohorts(ROOT,folder,run,inputs)
    base=ROOT/'reports/runs/completion-final-base-test-v1/sampling/tasks.private.jsonl'
    base_run=read(base.parent/'run.json')
    if sha(base)!=base_run['artifacts_sha256']['tasks.private.jsonl']:raise ValueError('fixed source task bytes changed')
    inputs[base.relative_to(ROOT).as_posix()]=sha(base)
    tasks=[json.loads(s) for s in base.read_text(encoding='utf8').splitlines()]
    if len(tasks)!=200 or {t['task_id'] for t in tasks}!=set(models['base']):raise ValueError('fixed task membership differs')
    if any(set(m)!=set(models['base']) for m in models.values()):raise ValueError('model task membership differs')
    categories=[('缺参澄清',{'missing_order','missing_target','missing_quantity','cancel_missing_order'}),
                ('错误恢复',{'recovery'}),('剩余步骤与意图变更',{'intent_switch','change_notify','cancel_notify'})]
    cases=[]
    for title,families in categories:
        candidates=[t for t in tasks if t['family'] in families]
        if not candidates:raise ValueError('predeclared category missing; do not replace from train')
        bad=[t for t in candidates if any(not m[t['task_id']]['evaluation']['success'] for m in models.values())]
        task=(bad or candidates)[0];tid=task['task_id']
        cases.append({'category':title,'task_id':tid,'family':task['family'],'visible':task['visible'],
            'selection':'first fixed-input-order task where at least one policy failed' if bad else 'no failure in category; first full-success example',
            'models':{name:{'source_path':locations[name][tid],'episode':m[tid]} for name,m in models.items()}})
    method_path=ROOT/'reports/runs/completion-parallel-train-v1/completion-parallel-train-v1-execution/episodes/000.json'
    method_run_path=method_path.parent.parent/'run.json';method_run=read(method_run_path)
    if sha(method_path)!=method_run['artifacts_sha256']['episodes/000.json']:raise ValueError('retained development episode changed')
    method=read(method_path)
    if method['status']!='failed' or method['failure_code']!='FINAL_FIELDS' or method['batch']['tool_calls_executed_confirmed']!=3:
        raise ValueError('predeclared development failure identity differs')
    for path in (method_path,method_run_path):inputs[path.relative_to(ROOT).as_posix()]=sha(path)
    result={'scope':'predeclared post-evaluation teaching subset, not causal evidence or main denominator',
            'policy_commit':POLICY_COMMIT,'inputs_sha256':inputs,'cases':cases,
            'separate_method_development_appendix':{'source_path':method_path.relative_to(ROOT).as_posix(),'episode':method}}
    out=ROOT/'reports/completion_three_cases.json'
    if out.exists():raise ValueError('never replace completed case artifact')
    lines=['# 三组冻结规则选择的真实对照','',
           '主结论以完整200 test为准。以下按训练前固定规则选择，每类输入顺序中第一条任一策略失败的任务；没有失败才展示该类第一条全成功例。四个策略全部列出，不按提升挑案例。','']
    for case in cases:
        lines += [f"## {case['category']}：{case['task_id']}",'',f"family={case['family']}；{case['selection']}",'',
                  '| 策略 | 严格成功 | 实际工具调用 | 模型回合 | 终止原因 | 原始记录 |',
                  '|---|---:|---:|---:|---|---|']
        for name,data in case['models'].items():
            e=data['episode']['evaluation'];path=data['source_path']
            lines.append(f"| {name} | {e['success']} | {e['actual_tool_calls']} | {e['model_turns']} | {e['stop_reason']} | [{Path(path).name}](../../{path}) |")
        lines += ['', '全部逐字模型输出、实际工具观察、状态和评分见[对照JSON](../../reports/completion_three_cases.json)。机制分析须与真实记录一致；同时改变训练、数值路径和采样行为不构成单因素因果证据。','']
    lines += ['## 独立方法调试附录：JSON能解析仍不符合业务Schema','',
              f"首条parallel-v1 train开发任务 `{method['task_id']}` 的三个只读工具实际执行完成，最终输出却是facts数组：",'',
              '```json',method['model_calls'][-1]['raw_engine_response'][0]['text'],'```','',
              '原合同要求facts对象及命名字段，因此保留FINAL_FIELDS失败。之后只澄清公开schema的v2提示用于固定8train+8validation，原失败未修补或移除。这是提示开发记录，不是SFT/DPO收益，也不占上面的三个最终test案例。',
              f"[原始开发轨迹](../../{method_path.relative_to(ROOT).as_posix()})",'']
    if any(sha(ROOT/name)!=expected for name,expected in inputs.items()):raise ValueError('case input changed during assembly')
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (ROOT/'docs/experiments/completion-three-cases.md').write_text('\n'.join(lines),encoding='utf8')
    print(out)


if __name__=='__main__':main()
