# 原规划补齐：冻结合同与真实执行边界

本轮使用用户允许的本机 Windows / RTX 5070 Ti Laptop 12 GB；没有云 GPU、外部强模型 API 或 Linux 环境。旧 Day 2–5 的源码提交、原始失败和结果均保留。本文规定新增实现和实验的口径；是否实际完成必须查询后续 `run.json`，不能从文件存在推定已训练。

正式矩阵见 [`completion_experiment_matrix.json`](../data/manifests/completion_experiment_matrix.json)，在项目训练前固定四组 SFT、两组 DPO、8 步 GRPO、统一主测试与独立诊断。源代码、合成测试、资源 profile 和正式模型收益是不同证据层级。

## 任务与数据

新增 `completion-task-v1` 使用原创合成账户，默认 train 1500、validation 100、test 200。`completion_tasks.py` 在生成前固定 split；账户组、订单/SKU 标识和措辞模板不得跨 split。十三类技能与三档难度在三 split 共享，因此只测试同业务域中新账户、参数组合和不同措辞，**不声称未见工具或新业务域泛化**。旧 Day 3 的 family 严格隔离合同与原 36 任务保持原样；两版本不能混称同一评测集。

完整任务含 private fixture、目标和未来用户回复；模型仅收到 `visible`。用户回填必须先有本回合模型 `ask`，随后才进入下一次模型请求。工具结果来自实际 `CommerceSandbox.call`。模型每轮生成 JSON 工具动作、补参或最终结构化事实；不存在自动补参、自动工具重试或把脚本参考答案伪装成模型输出。

原计划要求 1500–2000 条模型候选。本轮需要实际完成至少 1500 个 train 任务采样；失败仍计入原始候选分母。分别报告尝试数、实际有模型输出数、至少两次模型调用的多轮轨迹数、真实补参/错误恢复数和通过清洗数，不能把一次失败输出称为完整多轮成功样本。200 个 test 任务不进入训练、语义清洗、Judge 选样或偏好构造；模型与配置选定后才执行同协议的正式对照。

## 十五个实际工具

历史 `Sandbox` 仍暴露六工具；新增 `CommerceSandbox` 在相同严格校验、事务副本和幂等基础上增加九个工具：订单/商品列表、商品/物流/支付查询、取消报价/提交/查询，以及本地通知记录。全部真正读写合成业务状态，没有伪造外部支付、发送消息或真实客户订单。

取消只能针对 paid 未发货订单，报价绑定订单版本；取消提交归还库存、产生取消记录、返还当前全部模拟付款余额（本合同包含此前换货服务费）。初始 cancelled 订单被明确建模为初始全额退款，不能据此推断真实商户退款政策。取消与通知分别维护幂等账本；响应丢失后须使用原工具和原 payload 重试，不能换键或改变订单。通知的 `external_delivery=false`，永不发网络消息。

模型参数必须来自已公开 slots 或此前真实 observation；正确猜中 `QUOTE-0001` 仍无来源。金额使用整数分。未知提交会锁住原调用，第二次暂时失败也不会解除该锁。最终 success 同时要求真实状态、必要查询里程碑和所有规定 facts 一致；只查订单或只改变状态但未确认结果均不足。

## 四项评价

所有评价保留格式错误、超长、截断、工具失败和未完成任务，不先清洗再算成功率。严格 Pass@1 分母是全部冻结任务；同一任务多次采样属于候选组，不能当成多次独立任务后筛最好结果。

| 指标 | 分子 / 分母 | 解释 |
| --- | --- | --- |
| 严格 Pass@1 | 状态、必要步骤、事实与协议均成功 / 全部任务 | 当前合成环境中的一次完整任务成功 |
| 全动作结构率 | 严格动作 JSON 及对应字段/工具类型合法 / 所有实际模型输出 | 包含非法 kind 和无法解析的 JSON，补充工具候选分母的盲区 |
| 工具结构率 | 工具名与严格参数 Schema 合法 / 模型输出的工具候选 | JSON/类型结构检查；没有冒称任意程序 AST 语义准确率 |
| 参数无来源率 | 有无来源参数的调用 / 已完成 Schema 检查的调用 | 调用级而非自然语言全局幻觉率 |
| 计划里程碑率 | 实际完成的必要工具能力 / 所有任务必要能力 | 明确任务合同中的业务步骤覆盖，不等于通用 Planner 最优性 |

无适用分母时报告 null。记录真实 runtime 工具调用与模型候选拒绝，回放中产生的错误不能冒充生成阶段已执行的工具。记忆 full/window/summary 比较需真实达到窗口淘汰，逐例报告分支是否激活；旧 Day 5 五组 0/12 并未激活该差异。

## 本机模型与训练口径

新基础模型为官方 `Qwen/Qwen2.5-7B-Instruct`，revision `a09a35458c702b33eeacc393d103063234e8bc28`，配置、tokenizer 与四权重分片逐文件固定 SHA-256。采用 NF4 双量化、BF16 计算和 LoRA 以适配 12 GB；这是 QLoRA，需与未量化 LoRA 方案的差异一起报告。基础/SFT/DPO 对照使用同一量化方式，避免把不同精度误当后训练收益。

独立环境固定 LLaMA-Factory 0.9.5、PEFT 0.18.1、TRL 0.24.0、Transformers 4.57.6、bitsandbytes 0.50.2 与 PyTorch 2.11.0+cu128，实际环境以安装日志为准。`scripts/probe_qlora.py` 只测真实模型加载、一次生成和一次 LoRA 梯度更新，**不是完成 SFT 的证据**，其数据不进入正式训练集。

实际预检已发现 Python 3.14 与 LLaMA-Factory 0.9.5 所约束的 datasets 4.0.0 / dill 0.3.8 在 Arrow 指纹构造上不兼容；原始失败保存在 `completion-framework-preflight-v1`。未修改第三方源码或绕过依赖检查。训练另建 Python 3.13 / torch 2.14.0+cu130 环境，入口为 `setup_completion_py313.py` 和 `completion-py313.lock.txt`；其安装及后续输入验证仍以对应实际运行记录为准。旧 3.14 环境保留用于独立推理/显存探针，不能仅因 import 成功就称完整训练可用。

实际 7B 硬件探针使用最终可用的 Python 3.13 / CUDA 13.0 环境完成，见 `completion-7b-probe-v1`。首次生成把工具名误填到 `kind`，严格判为失败；此 train 侧探针之后仅补清楚 `kind` 固定枚举与字段分工，没有查看 test。单步梯度成功不证明最长样本可训练：正式四组 SFT 前必须由 `profile_completion_sft.py` 对最终冻结数据的上下文长度与监督投影位置 Pareto 候选、rank32、实际 Accelerator 包装的模型，完成 Adam 驻留后的 8 次梯度累积与 validation 前向。该有限 profile 不是所有输入都不 OOM 的证明；用于探测的适配器不会进入选模。

为避免对大量不监督的用户/工具位置分配完整词表 logits，SFT 使用“LLaMA-Factory 官方 Trainer + 本地精确监督位置 loss 扩展”。decoder 仍处理完整上下文；只在 `labels[t+1] != -100` 的 `t` 位置计算词表投影，使用固定 Transformers 的 `logits_to_keep` 和 `shift_labels` 公共接口。serial 保留所有实际 assistant 回合及 EOS；parallel 将两个实际请求分别导出，只监督对应请求的最后一条真实响应，历史 canonical assistant 内容保持不监督；no-tool 只有一条真实终态响应。batch=1 显式限定，没有截断 JSON。随机小型 CPU Qwen 的标准全 logits 与该实现已经做 loss、全部参数梯度、左/右 padding、跨多回合及不同监督长度梯度累积等价测试。这些只是数值单测，不冒充 7B 长序列 profile 或训练效果。

真实多轮采样入口为 `scripts/sample_completion.py`。默认拒绝 dirty 源码；开发用显式 `--allow-dirty` 并保存真实源码快照。每个完成批次独立压缩保存 JSONL，解压后包含全部原始响应、请求、工具事件和状态。压缩是存储方式，不删原始失败。输出目录必须不存在。`read_jsonl` 支持读取 `.jsonl.gz`。

`--backend vllm --endpoint http://127.0.0.1:18732` 接入另行固定的社区 Windows vLLM raw-token 服务；客户端逐请求验证官方模板 token 哈希、服务身份、生成 token IDs、原始解码与用量，只剥离最后的终止 EOS，不隐藏其余保留 token，也不修补 JSON。四线程并发用于真实采样，服务的版本、采样参数、模型和适配器哈希进入每次运行证据。社区 Windows 与 Transformers 的浮点/采样结果不假定逐位一致；最终 Base/SFT/DPO 正式对照必须统一 backend 和协议。

原规划剩余训练、BGE/Judge、N=4 偏好、DPO 两 beta、GRPO 和正式对照必须另有真实运行记录。原文要求真实 vLLM 服务和吞吐比较，并未强制 Linux。当前社区 Windows 实现必须记录其来源与兼容性差异；真实完成适配器部署后才能声称完成微调后服务，不能从 base 服务或 HTTP 夹具继承结论。模型 Judge 不是独立人工真值，AI 辅助审核也不证明维护者已经亲自掌握或完成产品体验。

`sample_preferences.py` 对选定 SFT 模型执行每任务 N=4、temperature=0.8 的真实多轮轨迹。只在完整可见 prefix 和真实 observations 相同处，使用最终成功/失败构造首个不同 assistant 动作的偏好。相同结果组不制造 winner，无相同上下文分歧和精确重复均留决策记录。这是用 episode 结果给单回合动作的启发式归因，不证明该动作的因果效果，也不是对整条轨迹 token 的 DPO。环境回包不会当成 assistant completion 监督。

`train_completion_dpo.py` 保留最初 TRL DPO 路径供检查，正式矩阵使用新增 `train_completion_lf_dpo.py` 调用 LLaMA-Factory 官方 DPO loss，beta 为 0.1 或 0.2、相同数据与 2 epoch 预算。policy 和 reference 均从同一选定 SFT 适配器初始化，reference 每个优化步前检查梯度、最终核验全 tensor 哈希。实际 tiny CPU 控制曾发现 named policy 的默认 best checkpoint 未重载，保留失败证据后新增严格按 `checkpoint/policy/` 加载并逐 tensor 验证。正式 SFT/DPO 导出也要与实际选中的 checkpoint 相等；实现具备此检查不等于正式训练已经执行。

`train_completion_grpo.py` 为额外的小规模可运行变体：四个当前策略动作一组、实际工具/当前策略继续交互获取奖励，权重为 0.3 格式、0.5 执行成功、0.2 仅成功时的效率；只对当前动作施加 policy loss，beta=0 不含 KL。显式 `loss_type=grpo`、`scale_rewards=group`、token 级 importance sampling，避免把 TRL 0.24 的默认 DAPO 归一化当作传统 GRPO。公开同分组数量和参数实际变化，不能把同分导致零梯度说成有效学习；不称完整 DeepSeekMath 复现。

## 长作业、冻结评价与计划框架

采样采用最多四个相互独立的 episode 连续补位。每批真实返回的模型输入和原文先写 `raw-model-batch-*.jsonl.gz`，然后才执行工具；新实现还在单个 episode 终态立即保存一份记录，原有按输入顺序的 cohort 批次继续作为主要清洗输入。`record_completion_vllm.py --chunk-size 100` 可在同一服务内分块采集。中断后的原始 run 不改成成功：已失败 run 或有已提交外部进程观察凭据的未知退出 run，仅在显式 `--train-partial-run` 下接受其连续持久化前缀。恢复起点是第一个未持久化任务，而非第一个失败任务。空恢复、超时、无输出和未知退出都保留。

`historical_replay.py` 分别认证生产源 Git A 与原始日志 Git B：先按原合同重放，再按新补参/同名事实约束记录独立的 `NEW_CONTRACT_REJECTION`。真实旧输出在新约束下失效，不被称为伪造。新 guard 的前置检查与里程碑/`authorized_effects` 后置评分不同；该 Mock 合同不代替真实交易系统的完整授权检查。

统一 cleaner 使用 `(task_id, variant)`，原 1600 个 serial 源任务、复用其 16 个 fixture 的 parallel 变体、24 个独立 no-tool 任务共 1640 个候选、1624 个独立源任务。它们共享 split 内 BGE 大于 0.92 去重与实际模型 Judge，不为补齐类别生成脚本答案。parallel 原始请求和原始响应逐字保留；终态澄清不伪造用户回包。详见 [no-tool 合同](completion_no_tool.md)与[完整教学](completion_walkthrough.md)。

`--enable-prefix-caching` 是明确的服务开关，实际值和源码身份进入 health/run；不假定与无缓存或另一 backend 逐 token 相同。第二个 13 条 train 探针同时包含连续补位、缓存与指代输入修改，不能把差异全部归因于缓存。最终模型比较须用同一 backend、缓存配置、采样预算和冻结任务。

24 条通用锚点位于 [`general_anchors.py`](../src/agentposttrain/general_anchors.py)，六算术、六结构阅读、六逻辑、六约束指令。标准答案不入模；Base/选定 SFT/选定 DPO 用相同 temperature=0、96 新 token 预算，锚点不参与模型选择。它只能检测这组局部原创算例上的退化。

新增 [`completion_planner.py`](../src/agentposttrain/completion_planner.py) 使用真实模型分别产生工具依赖 DAG 和逐回合工具动作；Executor 仍真实执行 Sandbox。模型只看到公开请求和实际观察；计划只含步骤与依赖，不索取内心思维链。`run_completion_planner.py` 默认固定前 26 条 validation（每 family 两条）执行五臂消融，独立于 200 test。所有臂重放实际输入；BGE 臂重放已保存 ranking 的选用，不冒称第二次重算 embedding。

| 子需求 | 当前实现与独立控制 | 真实模型证据边界 |
| --- | --- | --- |
| 串行依赖 | DAG 检查环和未知依赖，未就绪工具在实际执行前被拒 | 新 15 工具框架需另跑；旧 13 条 pilot 不是 Planner 证据 |
| 可并行子任务 | 主 DAG 执行器按确定性顺序调度；独立 parallel 补充使用三个真实 CPU worker 对同一冻结快照执行订单/物流/支付读取 | 8 train + 8 validation 需要实际模型候选，控制测试不计入候选；不宣称端到端加速，进程开销须保留 |
| 指代与中途改口 | 查询后用户说“刚刚查询的那一笔”，不再次给 order_id | 新指代版输入须有新 run；旧 pilot 使用此前显式槽位版本 |
| 剩余计划更新 | 实际用户改口触发再次模型规划，保存废弃的旧剩余步骤 | 单测成功是脚本控制，不能当模型成功率 |
| 失败恢复与记忆 | 实际错误保持步骤未完成；窗口淘汰和摘要注入逐请求计数 | 只有实际触发分支才能讨论记忆作用，不能从同分推断无用 |

训练选择规则在实际训练前固定：四组 SFT 按同一 validation 的最小 causal loss 选择，精确平分按较小 rank、再较小 learning rate；DPO 每个 beta 内按偏好 validation loss 选 epoch，但两个 beta 之间按同一完整 100 条 validation 的严格任务成功数选择，平分取 0.1。不直接比较不同 beta 缩放下的 DPO loss。全部 200 test 和 24 通用锚点都不得选 checkpoint 或调提示。

## 原 Day 3–4 算法十题

[`tree_graph_practice.py`](../src/agentposttrain/tree_graph_practice.py) 包含层序遍历、LCA、最大路径和、BST 校验、前序中序重建、岛屿计数、课程拓扑排序、单词拆分、LIS 和编辑距离。测试含循环/共享树节点拒绝、负数路径、2000 层链、对角不连通、拓扑重复边/环、子序列枚举和分词边界枚举。

树算法含输入校验，总时间 O(n)、额外空间 O(n)；LCA 按节点身份，节点缺失返回 None。重建要求唯一整数值，空树最大路径和返回 None，BST 严格不允许重复。岛屿四邻接，O(RC) 时间/空间且不修改输入。课程排序为确定性 Kahn；子节点排序使时间上界增加 `sum d log d`，不是无条件 O(V+E)。Word break 每候选长度含切片/哈希成本，宽松上界 O(n·L²)，L 是最长单词，额外 O(n+字典大小)。LIS 严格递增 O(n log n)、O(n)；编辑距离按 Unicode code point，O(mn)、O(min(m,n))，不处理字形簇规范化。

共同 Day 1–2 参考与训练脚手架位于 [`practice/common_practice`](../practice/common_practice/README.md)，理论和人工练习入口为[公共导学](common_theory_and_oral_practice.md)。这些实现与测试由 AI 辅助编写，不能替代本人闭卷实现和口述；五次旧开发记录保留各自原始 Git 身份和失败，正式复验另建目录。
