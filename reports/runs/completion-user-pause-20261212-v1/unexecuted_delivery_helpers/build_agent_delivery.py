"""Render delivery drafts only from the completed assembled experiment."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'artifacts/completion-final-docs-work/rendered'
RESULT = ROOT/'reports/completion_results.json'
r = json.loads(RESULT.read_text(encoding='utf8'))
for name, expected in r['inputs_sha256'].items():
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
        raise ValueError('assembled source input changed: '+name)
OUT.mkdir(parents=True,exist_ok=False)
date = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d')


def metric(row):
    return f"{row['numerator']}/{row['denominator']} ({row['value']:.2%})" if row['value'] is not None else 'null (无适用分母)'


def write(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n' if isinstance(value,dict) else value,encoding='utf8')


labels={'base':'Base','sft':'SFT','dpo':'DPO','grpo':'GRPO'}
main_table='| 模型 | 主测试严格 Pass@1 | 全动作结构率 | 工具结构率 | 参数无来源率 | 计划里程碑率 |\n| --- | --- | --- | --- | --- | --- |\n'
diagnostic_table='| 模型 | 通用锚点准确率 | 终态拒答/澄清成功 | 工具请求/实际输出 | 工具请求/全部任务 |\n| --- | --- | --- | --- | --- |\n'
for name,label in labels.items():
    item=r['final_models'][name];m=item['primary']['overall'];n=item['no_tool']
    main_table+='| '+label+' | '+' | '.join(metric(m[k]) for k in ['strict_pass_at_1','action_schema_rate','tool_schema_rate','unfounded_argument_rate','plan_milestone_rate'])+' |\n'
    diagnostic_table+='| '+label+' | '+' | '.join([metric(item['anchors']['accuracy']),metric(n['strict_success']),metric(n['observed_tool_request_rate']),metric(n['observed_tool_requests_per_fixed_task'])])+' |\n'
sft_table='| rank | LR | 实际更新 | 选中 validation CE |\n| --- | --- | --- | --- |\n'
for arm in r['sft']['arms']:
    sft_table+=f"| {arm['config']['lora_rank']} | {arm['config']['learning_rate']} | {arm['optimizer_updates']} | {arm['selected_validation_loss']:.10g} |\n"
dpo_table='| beta | 实际更新 | 本臂选中偏好 validation loss | 完整100 validation严格成功 |\n| --- | --- | --- | --- |\n'
for arm,val in zip(r['dpo']['arms'],r['dpo']['selection']['validation_rollouts']):
    dpo_table+=f"| {arm['beta']} | {arm['optimizer_updates']} | {arm['selected_validation_loss']:.10g} | {metric(val['strict_pass_at_1'])} |\n"
framework_table='| 框架 | 严格成功 | 实际模型调用 | 工具调用 | 发生窗口淘汰的任务 | 含摘要的实际模型调用 |\n| --- | --- | --- | --- | --- | --- |\n'
for name,arm in r['framework']['arms'].items():
    framework_table+=f"| {name} | {metric(arm['strict_pass_at_1'])} | {arm['actual_model_calls']} | {arm['actual_tool_calls']} | {arm['episodes_with_dropped_pairs']} | {arm['actual_calls_with_extractive_summary']} |\n"
throughput_table='| 并发 | 请求 | 实际输出 token | 批次墙钟 s | 输出 token/s | P50 s | P99 s |\n| --- | --- | --- | --- | --- | --- | --- |\n'
for arm in r['throughput']['responses']:
    throughput_table+=f"| {arm['concurrency']} | {arm['requests']} | {arm['completion_tokens']} | {arm['wall_seconds']:.3f} | {arm['output_tokens_per_second']:.3f} | {arm['p50_seconds']:.3f} | {arm['p99_nearest_rank_seconds']:.3f} |\n"
selected_beta=r['dpo']['arms'][r['dpo']['selection']['selected_index']]['beta']
report=f'''# 本机真实补全实验

汇总时间：{date}（UTC+8）。机器为 Windows / RTX 5070 Ti Laptop 12 GB；没有外部模型 API 或远端算力。数据、权重、框架、原始输出、异常和实际运行时间均在 [`completion_results.json`](../../reports/completion_results.json) 的输入 SHA 链及对应 run 中。汇总器只复核已记录身份和分母，独立逐轨迹审计另列；没有把汇总器称为外部签名认证。

## 1. 固定数据和实际训练量

原主任务为1500 train / 100 validation / 200 test。补充16个 parallel 变体和24个独立 no-tool 候选后，primary 共1640候选、1624个独立源任务。另8个 parallel-v1 train 开发失败保留；1648是完成候选账本，不能当全部基础设施请求数或账户数。

真实新合同回放与清洗为642个L2合格候选 → 43个BGE代表 → 34个Judge接受的业务episode。最终训练19个业务episode编码20行，加4行原创通用对话，共24行；验证15个episode编码16行。通用数据4/24=16.67%行，142/2992=4.75%监督token，只有4个实际唯一通用问题。原清洗v1只得到6行的负结果全部保留。方法修正由train反例触发，>.92阈值与固定代表顺序保留；新方法×新Judge事前固定，不按保留数量择优。详见[数据方法](../completion_data_methods.md)和[清洗修订记录](completion-clean-method-v2.md)。

## 2. 四臂SFT与真实偏好

{sft_table}
每臂两epoch/同24与16行/累积8，共6次更新。按共同validation CE选中rank16/lr1e-4；不是从test选择。低teacher-forcing loss不等于多回合成功，训练token归一化与验证逐序列宏平均的分母也不同。[实际SFT曲线与记录](completion-sft-results.md)保留原TensorBoard事件和原始图。

选中SFT对65 train+26 validation任务各采样N=4、temperature0.8，共364条终态轨迹、1666次实际模型输出。得到22个train对（14任务）和6个validation对（4任务）；73/91组同质，不补造输家。chosen/rejected为相同真实prefix之后的首个分歧动作，完整episode结果用于启发式标注，不是动作因果识别或全轨迹token DPO。[偏好案例和分母](completion-preference-results.md)。

## 3. 两个DPO臂与小规模GRPO

{dpo_table}
两臂都从同一SFT开始，各22/6偏好对、2epoch、44微批/12更新，末2行窗口保留。官方LF sigmoid DPO，reference无梯度且前后全tensor哈希相同；每臂按自身偏好validation loss选epoch，跨beta按100validation严格成功选中beta={selected_beta}，平分规则预先固定。不同beta缩放下的loss不能直接比较选优。

![真实DPO曲线](../../reports/runs/completion-summary-figures-v1/dpo-curves.png)

GRPO实际{r['grpo']['optimizer_updates']}步，{r['grpo']['sampled_actions']}个当前策略动作、{r['grpo']['group_count']}组；{r['grpo']['homogeneous_groups']}组同质，实际参数是否改变：`{r['grpo']['parameters_changed']}`。格式/执行/成功时效率权重.3/.5/.2，beta=0，policy loss只覆盖首个当前动作，续跑完整episode给奖励。预声明末checkpoint，不用validation/test再挑一次。组内奖励和optimizer步数都不是最终Pass@1。

![实际逐组奖励](../../reports/runs/completion-summary-figures-v1/grpo-rewards.png)

两次资源负尝试保留：最初准备方式把巨大词表矩阵升FP32；修订为保持原BF16矩阵和FP32 norm后，实际变长训练仍慢且观察到共享显存。统一采用官方每train微批forward后/backward前释放unused cache，并重新做含真实顺序窗口的profile。v4 profile最大reserved14.527GiB不代表物理独立显存驻留，慢窗口1079.64秒仍保留；这些修订不声称逐位等价或已经证明唯一性能原因。完整说明见[内存记录](completion-memory-layout.md)。

## 4. 同一协议四模型比较

{main_table}

{diagnostic_table}

![四模型固定分母](../../reports/runs/completion-summary-figures-v1/four-model-comparison.png)

所有主测试均为相同200任务、temperature0、256新token、同一原始token vLLM服务/量化/cache配置；24锚点使用96token，12 no-tool另列256token。失败、截断和无法解析均保留。参数无来源率只在Schema合格调用中统计，不能外推为全局幻觉率；no-tool实际调用数为0不能代替动作结构或拒答准确率。锚点只是局部原创题，不证明全面无遗忘。没有新增test调参或统计显著性声明。

三个详细案例依据选模前已提交的类别/输入顺序规则抽取，包含全部四模型的原始轨迹：[逐例阅读](completion-three-cases.md)。成功和失败均按同一规则呈现，不挑三条漂亮故事冒充整体收益。

## 5. 五种框架与实际部署

{framework_table}

五臂固定同26条validation、同一选中DPO；不是另一份200test。54检索文档中15个工具可执行、39项只供发现。是否发生淘汰、摘要、重规划要看实际计数；没有触发不能宣称该机制有效或无效。

{throughput_table}

部署实际加载选定DPO适配器，额外1次预热后并发1/4各16请求，最多64输出token，prefix cache关闭。启动{r['throughput']['startup_seconds']:.3f}秒。请求延迟截至HTTP body读取，批次墙钟包含解析/日志等开销；16样本最近秩P99等于最大值，不是线上SLA。比较仅说明该负载的并发吞吐，不是未测的Transformers加速比，也不是PagedAttention单因素因果实验。来源为固定社区Windows vLLM，不冒充官方Linux环境。

## 6. 复现与面试阅读

[逐步原理与追问](../completion_walkthrough.md) → [新checkout复现](../completion_reproduction.md) → [公开编码输入恢复](../portable_sft_data.md) → [逐条需求与证据](../../reports/completion_requirement_evidence.json)。公开适配器身份和下载校验见 `reports/completion_adapter_release.json`。

这是AI辅助完成的本机合成环境学习项目。模型Judge不是人工真值；原业务合同不是生产交易授权系统；小样本、单seed、共享family和同模型族生成/判断都限制结论。闭卷编码、真实产品体验、真人模拟面试与个人熟练度没有由脚本完成，仍需本人实践。
'''
write('docs/experiments/completion-final-results.md',report)
readme=f'''# AgentPostTrain

本地可回放的工具调用后训练实验：15个有状态工具、真实Qwen2.5-7B候选、执行/BGE/Judge清洗、四臂QLoRA SFT、两个beta DPO、小规模GRPO，以及同协议四模型评价。原始失败、资源负尝试、真实Commit和实验日志均保留。

本机正式补全结果（{date}，UTC+8）：

{main_table}

完整200主测试、24通用锚点、12终态拒答/澄清分别计分母。训练有效量为24行/19业务episode，DPO22个train对/14任务；1640个原始候选不能被称为1640条有效训练样本。实际资源限制与未改善结果见完整报告。

```mermaid
flowchart LR
    A[1500+100模型候选与补充变体] --> B[结构/真实回放/BGE/Judge]
    B --> C[24训练行 四臂SFT]
    C --> D[N=4执行偏好]
    D --> E[两beta DPO]
    C --> F[8步GRPO]
    E --> G[同200/24/12评价]
    F --> G
    G --> H[五框架与真实LoRA服务]
```

- [完整真实结果、分母和曲线](docs/experiments/completion-final-results.md)
- [一步步实现原理与面试追问](docs/completion_walkthrough.md)
- [从新checkout开始复现](docs/completion_reproduction.md) · [恢复原SFT输入](docs/portable_sft_data.md)
- [三个真实四模型案例](docs/experiments/completion-three-cases.md)
- [逐条原规划证据](reports/completion_requirement_evidence.json) · [机器可读汇总](reports/completion_results.json)
- [公开适配器与实际下载校验](reports/completion_adapter_release.json) · [服务来源与安装](practice/vllm_local/README.md)
- [历史Day2–5 README](docs/history_pre_completion_readme.md) · [实验索引](docs/experiments/README.md)

代码入口：`commerce.py`负责状态/事务/幂等，`dialogue.py`负责公开交互和参数来源，`historical_replay.py`认证旧源与原日志，`unified_clean.py`连接候选，`lf_sft.py`/`lf_dpo.py`处理实际训练扩展，`completion_planner.py`处理可观察计划与记忆；均在 `src/agentposttrain/`。运行入口见 [scripts/README.md](scripts/README.md)。

只使用本机GPU，teacher/Judge为固定本地模型，服务为有来源的社区Windows vLLM；没有声称外部强模型API、官方Linux验证、未见工具泛化、生产交易安全或本人已完成闭卷练习。共享技能结构、低有效样本量与同模型族判断偏差须随结果一起阅读。
'''
write('README.md',readme)
panel={'schema_version':1,'project':'AgentPostTrain',
       'pipeline_nodes':['15有状态工具 / 分离任务','真实7B候选 / 三层清洗','四臂QLoRA SFT','N=4执行偏好 / 两beta DPO','8步GRPO / 同协议四模型','五框架 / 实际LoRA服务'],
       'metricrows':[{'name':'Primary候选 / 独立任务','value':'1,640 / 1,624','scope':'parallel复用16源任务；原始候选不是训练行'},
                     {'name':'SFT训练行 / 业务episode','value':'24 / 19','scope':'含4通用行；validation16行'},
                     {'name':'通用行 / 监督token占比','value':'16.67% / 4.75%','scope':'4/24行；142/2992监督token'},
                     {'name':'DPO train / validation对','value':'22 / 6','scope':'来自14/4任务；364真实N4轨迹'},
                     {'name':'所选DPO主测试Pass@1','value':metric(r['final_models']['dpo']['primary']['overall']['strict_pass_at_1']),'scope':'固定200；完整四模型另列'},
                     {'name':'部署输出token/s 并发1 / 4','value':' / '.join(f"{x['output_tokens_per_second']:.2f}" for x in r['throughput']['responses']),'scope':'各16请求；不代表HF加速或线上SLA'}],
       'plots':[{'kind':'bar','title':'Frozen 200-task strict Pass@1','x_label':'Predeclared model role','y_label':'Strict Pass@1',
                 'labels':list(labels.values()),'values':[r['final_models'][n]['primary']['overall']['strict_pass_at_1']['value'] for n in labels],
                 'source':'reports/completion_results.json; four immutable 200-task raw sampling records'}],
       'plot_note':'Same fixed tasks/backend/temperature/cache. 24 anchors and 12 no-tool diagnostics have separate denominators. Single seed, no significance or universal improvement claim.',
       'limitations':['本地7B同时担任teacher/Judge，非人工真值','训练仅24行/19业务episode；13技能family共享','Mock环境不是生产交易授权系统','社区Windows vLLM；真实慢速与资源负尝试保留','闭卷编码/产品体验/真人模拟仍需本人完成'],
       'evidence':[{'title':'完整模型结果与分母','url':'https://github.com/FishBall30/AgentPostTrain/blob/main/docs/experiments/completion-final-results.md'},
                   {'title':'真实运行汇总与SHA链','url':'https://github.com/FishBall30/AgentPostTrain/blob/main/reports/completion_results.json'},
                   {'title':'原始需求逐条证据','url':'https://github.com/FishBall30/AgentPostTrain/blob/main/reports/completion_requirement_evidence.json'}]}
write('reports/completion_pdf_panel.json',panel)
def evidence(path,description): return {'path':path,'description':description}
requirements=[
 {'id':'AGENT-01','status':'verified','evidence':[evidence('src/agentposttrain/commerce.py','15 executable stateful synthetic business tools'),evidence('tests/test_commerce.py','Schema, state, transaction, version and idempotency controls'),evidence('tests/test_dialogue_v2.py','Clarification/provenance/current-contract controls')],
  'limitations':['Mock state only; no external payments or messages. Post-hoc authorized-effects scoring is distinct from pre-execution schema/provenance gates.'],'denominators':{'executable_tools':15}},
 {'id':'AGENT-02','status':'local_alternative_verified','evidence':[evidence('reports/runs/completion-teacher-recovery-coverage-v1/coverage.json','Exact retained/recovered serial sampling ranges'),evidence('reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution/run.json','Authenticated primary candidate lineage and separate variants')],
  'limitations':['Pinned local Qwen7B replaces unavailable external strong-model API. Primary candidate counts include failed outcomes. 1648 complete-record ledger excludes unclosed infrastructure raw prefixes/retries.'],'denominators':{'serial_train':1500,'serial_validation':100,'primary_candidates':1640,'independent_source_tasks':1624,'retained_parallel_development_records':8}},
 {'id':'AGENT-03','status':'local_alternative_verified','evidence':[evidence('reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution/run.json','Actual structure/replay/BGE/Judge cleaning with encoded row/token denominators'),evidence('docs/experiments/completion-clean-method-v2.md','One predeclared train-driven method correction and retained negative baseline')],
  'limitations':['Local model Judge is not human ground truth. Fixed public behavior groups and all128-character chunk pooling do not prove full semantic equivalence; same model family may share biases.'],'denominators':{'L2_candidates':642,'BGE_representatives':43,'accepted_business_episodes':34,'train_encoded_rows':24,'validation_encoded_rows':16,'heldout_primary':200}},
 {'id':'AGENT-04','status':'verified','evidence':[evidence('reports/runs/completion-final-base-test-v1/sampling/run.json','Actual pinned 7B full test inference'),evidence('reports/runs/completion-final-base-test-v1/sampling/summary.json','All failures retained in full metric denominators')],
  'limitations':['AST denotes strict action JSON and tool schema. Argument provenance rate is conditional on schema-valid calls; milestones are this synthetic contract, not general planning optimality.'],'denominators':r['final_models']['base']['primary']['overall']},
 {'id':'AGENT-05','status':'verified','evidence':[evidence('reports/runs/completion-sft-selection-v1/run.json','Four actual LF arms, validation-only selected checkpoint'),evidence('docs/experiments/completion-sft-results.md','True event curves, exact selected tensors, actual two-epoch budgets'),evidence('docs/portable_sft_data.md','Public encoded data reconstruction and strict original Arrow identity')],
  'limitations':['NF4/QLoRA with exact selected supervised-position projection; not full-parameter or unquantized training. General dialogue is original licensed teaching material, not a claimed downloaded ShareGPT corpus. Very small effective training set.'],'denominators':{'arms':4,'epochs_per_arm':2,'updates_per_arm':6,'train_rows':24,'validation_rows':16,'business_episodes_train':19,'general_rows':4,'general_unique_prompts':4,'general_supervised_tokens':142,'all_supervised_tokens':2992}},
 {'id':'AGENT-06','status':'verified','evidence':[evidence('reports/runs/completion-preferences-n4-v1/completion-preferences-n4-v1-execution/run.json','Actual selected-SFT N4 sampling'),evidence('docs/experiments/completion-preference-results.md','Pair lineage, first divergent raw action and homogeneous groups')],
  'limitations':['Episode outcome assigned heuristically to one action; not causal identification or trajectory-token DPO. No synthetic loser or quota filling.'],'denominators':{'tasks':91,'N':4,'actual_rollouts':364,'actual_model_outputs':1666,'homogeneous_groups':73,'train_pairs':22,'validation_pairs':6,'train_pair_source_tasks':14,'validation_pair_source_tasks':4}},
 {'id':'AGENT-07','status':'verified','evidence':[evidence('reports/runs/completion-dpo-selection-v1/run.json','Two beta arms and full100 validation selection'),evidence('reports/runs/completion-summary-figures-v1/dpo-curves.png','Actual preserved TensorBoard scalar curves'),evidence('reports/completion_results.json','Same-protocol four-model full200 comparison')],
  'limitations':['Official LF sigmoid DPO plus named-reference/checkpoint and selected-position extensions. Changed base precision is not bitwise equivalent to failed earlier preparation. Resource-negative attempts are retained and excluded from selection.'],'denominators':{'betas':[.1,.2],'epochs_each':2,'train_pairs':22,'validation_pairs':6,'microbatches_each':44,'updates_each':12,'cross_beta_validation_each':100,'final_test_each':200}},
 {'id':'AGENT-08','status':'verified','evidence':[evidence('reports/runs/completion-grpo-eight-steps-v1/run.json','Actual TRL small GRPO run, generation/continuation/parameter identity'),evidence('reports/runs/completion-summary-figures-v1/grpo-rewards.png','Actual four-sample group reward ranges and means')],
  'limitations':['First-action token policy gradient with complete-episode continuation reward; KL beta0. Homogeneous groups may have zero relative advantage. Predeclared final checkpoint, not broad RL or full DeepSeekMath reproduction.',f"Actual parameters_changed={r['grpo']['parameters_changed']}; optimizer step count alone is not learning efficacy."],
  'denominators':{k:r['grpo'][k] for k in ('optimizer_updates','sampled_actions','group_count','homogeneous_groups')}},
 {'id':'AGENT-09','status':'local_alternative_verified','evidence':[evidence('reports/runs/completion-trained-adapter-vllm-throughput-v1/run.json','Actual selected-DPO service and two throughput phases'),evidence('practice/vllm_local/README.md','Pinned community Windows origin, setup, cache and timing scope'),evidence('reports/portfolio_delivery/requirement_interpretations.json','Separate clarification preserves original requirement wording')],
  'limitations':['Community Windows vLLM is explicitly identified; not official Linux deployment. Comparison is concurrency1/4, not an unmeasured HF speedup or isolated PagedAttention causal effect. P99 of16 equals maximum.'],'denominators':{'warmup_requests':1,'requests_each_phase':16,'concurrency':[1,4],'max_new_tokens':64}},
 {'id':'AGENT-10','status':'verified','evidence':[evidence('src/agentposttrain/completion_planner.py','Actual visible DAG, replanning, window/summary, BGE and executor contract'),evidence('reports/runs/completion-five-frameworks-v1/completion-five-frameworks-v1-execution/run.json','Five actual same-DPO framework arms and branch-activation counts')],
  'limitations':['54 discovery documents contain only15 executable tools; archived ranking replay is not an independent embedding recomputation. No memory efficacy claim without actual eviction/summary activation.'],'denominators':{'arms':5,'validation_tasks_each':26,'retrieval_documents':54,'executable_tools':15,'discovery_only_entries':39}},
 {'id':'AGENT-11','status':'verified','evidence':[evidence('docs/experiments/completion-three-cases.md','Predeclared three-category case selection, all four raw model trajectories'),evidence('docs/completion_walkthrough.md','Stepwise implementation and interview follow-ups'),evidence('docs/day5_reading_notes.md','Source-linked DPO/GRPO/ReAct reading'),evidence('docs/completion_data_methods.md','Source-verified data-method scope'),evidence('reports/runs/completion-summary-figures-v1/run.json','Actual curve inputs and figure hashes')],
  'limitations':['Cases follow a predeclared rule and do not replace whole-test results. Reading notes do not claim full paper reproduction or personal mastery.'],'denominators':{'before_after_cases':3,'models_per_case':4,'primary_test_each':200}},
 {'id':'AGENT-12','status':'verified','evidence':[evidence('src/agentposttrain/tree_graph_practice.py','Ten original Day3/4 reference exercises'),evidence('tests/test_tree_graph_practice.py','Independent enumerated/boundary controls'),evidence('src/agentposttrain/interview_algorithms.py','Day5 six implementations'),evidence('docs/day5_algorithms.md','Complexity and oral/live-coding practice instructions')],
  'limitations':['Implementation/tests verified; unaided timed coding and user proficiency are human_pending and not simulated by AI.'],'denominators':{'Day3_4_exercises':10,'Day5_implementations':6}}
]
write('reports/completion_requirement_evidence.json',{'schema_version':1,'repository':'AgentPostTrain',
      'source_requirement_catalog':'reports/portfolio_delivery/original_requirements.json',
      'scope':'Original AGENT01-12 executable plan mapped to actual local records. Original catalog task/acceptance text is not rewritten; AGENT09 interpretation is separate. Human practice is not claimed.',
      'requirements':requirements})
print(json.dumps({'status':'rendered_drafts_not_installed','directory':str(OUT),'result_sha256':hashlib.sha256(RESULT.read_bytes()).hexdigest()},ensure_ascii=False))
