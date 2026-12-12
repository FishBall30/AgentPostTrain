# AgentPostTrain

## 原规划补全进度（2026-12-12）

正在推进真实 Qwen2.5-7B 后训练链，**项目 SFT/DPO/GRPO 尚未正式运行**。已扩展到 15 个实际有状态工具、13 类任务、1500 train / 100 validation / 200 test，并固定 [任务与评价协议](data/manifests/completion_protocol.json)。[完整合同与边界](docs/completion_contract.md)区分已经实现、实际运行和仍待验收的内容。

首次真实 7B train 侧 13 类多回合 pilot 为 **6/13 严格成功**，47 次模型输出、32 次实际工具调用；[原始记录](reports/runs/completion-7b-pilot-v1/run.json)和[逐项说明](docs/experiments/completion-7b-pilot-v1.md)保留全部失败。第二次[连续补位与显式 cache 探针](docs/experiments/completion-7b-cache-pilot-v1.md)也为 6/13，完整动作结构 46/47，真实生成 100.593 秒；同时改变了多个条件，不冒称单变量加速或模型收益。

独立 CPU 开发检查 [v9](reports/runs/completion-development-checks-v9/run.json)实际通过 **347 项测试**及 Day 2/3 回归；此前 v8 的断言层级错误与实际 named-policy DPO checkpoint 控制失败均保留。小模型数值/控制测试、一次 7B LoRA 参数更新、通用合成教学训练，都不等于完整项目训练完成。

真实社区 Windows vLLM 已完成 base 模型 API 与并发探针，公开来源及原始日志在 [服务证据包](practice/vllm_local/README.md)；微调后适配器服务尚待真实验证。原规划没有强制 Linux，平台来源与修改仍须明示。共享教学包括 [基础包](practice/common_practice/README.md)、[GQA/KV/SigLIP/恢复训练](practice/common_practice_expansion/README.md)、[数据方法阅读](docs/completion_data_methods.md)和[证据阅读路线](docs/evidence_reading_guide.md)。

## Day 5：推理架构与真实 GPU 实验

2026-12-10 开始启用独立 GPU 环境：固定 Qwen2.5-1.5B-Instruct 原始指令模型、BGE 中文检索、Plan-and-Execute、滑窗和结构化摘要、受限 JSON 动作执行与回放验证。当前版本的训练状态仍是 **未运行项目 SFT/DPO**。原计划的微调后模型/vLLM服务、吞吐对照、训练曲线不与本地推理混称。

```mermaid
flowchart LR
    U[公开用户请求] --> R[BGE 候选工具检索]
    R --> P[Planner 结构化步骤与依赖]
    P --> E[Executor 单个 JSON 动作]
    M[窗口与已观察状态摘要] --> E
    E --> V[动作 / 来源 / 预算 / 幂等门禁]
    V --> S[六工具有状态沙箱]
    S --> M
    E --> L[真实请求响应与失败轨迹]
    L --> A[独立初始状态回放与消融汇总]
```

- [逐步实现与复现教程](docs/day5_walkthrough.md)：完整 Day 5 清单、五组消融与平台边界。
- [DPO / GRPO / ReAct 阅读笔记](docs/day5_reading_notes.md)、[面试 STAR 与学习模板](docs/day5_interview.md)、[六个算法实现与手推练习](docs/day5_algorithms.md)。
- `configs/day5.json` 固定模型、预算和五组实验；实验结论以 [实验索引](docs/experiments/README.md) 中的正式记录为准。单元测试的脚本后端和 HTTP 夹具不算模型成绩。
- Day 5 历史时点没有 WSL/Linux；`serve_day5.py` 保存了当时的真实平台阻塞。之后新增的社区 Windows vLLM 证据见本页顶部，不能反写为 Day 5 已部署。
- 检索目录为 **54 份文档，6 个可执行工具 + 48 份发现阶段干扰文档**；不会以文档数量冒充可执行工具数量。

**正式 GPU 评测已完成，五组均为 0/12 严格任务成功。** 已推送代码 A `466b946ade1f26bbd496d60df194062f68ebd56b`，并在全新克隆、新环境执行：245 项测试通过，116 次真实 Qwen 调用，33 次非法 JSON、23 次参数非法、4 次参数无来源导致终止；[13 项证据审计](reports/runs/day5-evidence-audit/audit_result.json)全部通过。BGE 的 12 条单工具查询 Recall@6=12/12，不能代替端到端成功率。

[正式实验与完整复现证据](docs/experiments/20261210T225753216064+0800-day5.md) · [当日日报与两轮 train 零分记录](docs/daily/2026-12-10-day5.md)。实际轨迹过早失败，未发生窗口淘汰或摘要注入，不能声称已经验证记忆收益。工程测试通过不等于模型业务能力达标，原始失败全部保留。

下文 Day 2–4 数据与状态描述的是各自历史阶段，供证据追溯。

面向受控模拟业务的工具调用数据、执行验证与后训练学习项目。

**Day 4 历史阶段：离线 SFT 输入准备，实际开发日期为 2026-12-07。** 当时在已验证的六工具沙箱与 Day 3 轨迹上，实现消息构造、真实 Qwen tokenizer 编码、逐 assistant 回合 loss mask、右侧 padding 和偏好可用性审计。该阶段延续“模型实验配置后再运行”的选择，未下载模型权重、执行模型 forward 或 LoRA/SFT/DPO；Day 5 推理进展见本页顶部与[实验索引](docs/experiments/README.md)。

## Day 4 历史交付范围

- 只接收通过真实回放且关联正确的轨迹，消息不包含私有 goal、fault 或尚未发生的用户补参；工具定义与沙箱同源。
- 固定官方 `Qwen/Qwen2.5-1.5B-Instruct` tokenizer/profile revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，八文件约 11.5 MB；[清单与哈希](data/manifests/qwen_tokenizer.json)可查。Windows x64 Python 3.14 的 [20 项固定依赖](requirements/day4.lock.txt)不包含 torch。
- 每个 train assistant 回合一个样本。历史、用户与工具内容 `labels=-100` 但 `attention_mask=1`；当前回答及结束标记受监督，模板末尾换行不受监督。完整官方模板分词并校验边界，不预 shift labels，不做 packing，超长整回合拒绝。
- 偏好审计保留 train 可用对为 0、test 四个真实差异；不移动 held-out 任务填补训练数据。解析交叉熵检查不是 Qwen 模型 loss。

[Day 4 正式记录](reports/runs/20261207T122854613770+0800-day4/run.json)绑定代码 A `61e58b3af15acb8eeecd4ae9d8dca7b08bb890c7`：146 项测试通过；12 个 train 对话转换为 68 个 assistant 回合样本，监督 3,927 个 token，输入共 111,227 个 token，单例长度 1,100–2,475，编码拒绝 0。输入总量包含各回合重复历史，68 例不等于 68 个独立任务。[全新 GitHub 克隆、新环境、新 tokenizer 下载](reports/runs/day4-clean-clone/run.json)完成，11 个准备产物与开发运行逐字节一致。

**训练样本人工 review 仍为 pending；Day 4 未执行模型 forward 或训练。** 该阶段统计见[正式 summary](reports/runs/20261207T122854613770+0800-day4/dataset/summary.json)，原理、命令与面试追问见 **[Day 4 SFT 输入讲解](docs/day4_walkthrough.md)**。

[独立审计](reports/runs/day4-evidence-audit/audit_result.json)的 10 项检查全部通过：不调用项目 encoder/msg builder 来复核自身，直接用官方 tokenizer 重算训练 token/labels，并核对来源、消息时序、padding 与偏好隔离。完整说明见[正式实验](docs/experiments/20261207T122854613770+0800-day4.md)。

## Day 3 实际结果

[正式实验](docs/experiments/20261206T123429164852+0800-day3.md)绑定干净代码 A `ec3250333565395d7c4a410ab786e709bcc01b1e`：93 项测试通过，Day 2 回归通过；14 个产物在独立重建和全新 GitHub 克隆中逐文件哈希一致。

36 个原创任务形成 220 个参考/负对照候选；L1 拒绝 28，L2 拒绝 120，精确去重 36，保留 36（每 split 12）。脚本 reference 严格成功 36/36，no_retry 为 32/36；test 分别 12/12、8/12。保留故障失败与原始观察，**不是 LLM 成绩或人工审核清洗精度**。完整分母及局限见实验报告。

## Day 2–4 历史入口

Day 2/3 离线业务管线仅用 Python 标准库和 Git。Day 4 新增真实 tokenizer 依赖，需要仓库虚拟环境；仍无需 GPU、API Key 或模型权重。当前实测解释器为 Windows x64 Python 3.14.6；Day 4 锁文件针对这一平台的 Python 3.14，不能直接视为其他平台已经验证。

先进入仓库根目录，安装器会创建或检查 `.venv`，无需手动激活。本机路径如下，其他机器替换为实际克隆目录：

```powershell
Set-Location D:\learning\interview_prep\projects\AgentPostTrain
python scripts/setup_day4.py
.venv/Scripts/python.exe scripts/fetch_tokenizer.py
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_*.py' -v
.venv/Scripts/python.exe scripts/run_day4.py --output reports/runs/day4-manual
.venv/Scripts/python.exe scripts/demo_sandbox.py
.venv/Scripts/python.exe scripts/show_tools.py
```

- 安装和下载保留 TLS 验证；默认 CA 来自 Git 安装目录，可用 `--ca-bundle` 指定有效 CA。下载器只允许固定 tokenizer/profile 文件，不下载权重。
- 全套测试覆盖业务契约、回放与编码边界；通过数量须看实际日志。
- `run_day4.py --output` 必填且目录必须不存在；再次运行请使用新目录。输出三个 split 的对话、仅 train 的 token-label 例子、编码/偏好决策、padding/解析 loss 探针和待人工审阅样本。
- 演示输出四个脚本驱动的合成场景：正常六工具链、缺参后脚本补参、提交后响应丢失及同键恢复、缺货拒绝。
- Schema 命令输出六个工具的实际参数定义，不调用模型。
- 每条命令后可用 `$LASTEXITCODE` 查看退出码。演示与测试失败会返回非零。

Day 3 离线管线入口如下，`--output` 必填，使用尚不存在的目录：

```powershell
python scripts/run_day3.py --output reports/runs/day3-manual --seed 20261206 --variants-per-family 4
```

它生成任务、脚本候选及声明过的负对照，执行回放清洗，并分别评价 `reference` 与 `no_retry` 每任务一次的尝试。默认配置为 **9 个语义场景族 × 4 个变体 = 36 个任务**，三个 split 和三种难度各 12 个任务；这些是生成配置，不是预填的运行成绩。候选数量、清洗计数、错误和指标均以实际产物为准。

历史链路见 **[Day 3 离线实现讲解](docs/day3_walkthrough.md)**；六工具手算例子和工程边界见 [Day 2 实现讲解](docs/day2_walkthrough.md)。Day 4 从这些已验证的固定输入继续，详见[新教程](docs/day4_walkthrough.md)。完整入口与参数见 [scripts/README.md](scripts/README.md)。

## Day 3 的任务、清洗与评价

每个任务有独立合成订单和库存。策略只得到用户指令、意图、已知槽位、幂等键和工具定义；评测器持有初始状态、故障、预先固定的用户回复及目标。缺参时明确询问，收到匹配回复才继续，未收到回复时保留澄清结果。所有工具 observation 来自实际沙箱调用，不由脚本伪造成功文本。`reference` 有一次受控重试，`no_retry` 不重试；二者均为脚本策略。

训练、验证、测试按整个 family/template/group 隔离，同族变体不跨集合。当前只有九个人工设计场景族，不能据此声称统计独立的泛化性能。默认 36 个任务不是原计划的 1,500–2,000 条模型合成轨迹或 200 条独立模型测试。

清洗依次执行 L1 结构/工具 Schema 检查、L2 从独立初始状态实际回放并验证返回/参数来源/最终状态/结构化事实、L3 **同一任务的精确轨迹去重**。负对照包括精确重复、虚构 observation、错误 final facts、错误状态哈希、未知工具和猜造报价 ID；它们明确标为人为构造，不冒充自然发生的模型失败。通过的候选按 split 分别导出。Day 3 的 event 文件本身不是 SFT/token-label 格式；Day 4 增加了转换与验证，实际模型训练仍未运行。

| 报告指标 | 分子 / 分母与边界 |
| --- | --- |
| `tool_schema_rate` | 工具名与参数结构/类型合法的调用数 / 全部调用数；不是语义参数准确率 |
| `episode_success_rate` | 回放、目标、结构化事实和协议全部通过的任务数 / 全部任务数；每任务仅一个预选候选，不是 LLM Pass@1 |
| `plan_milestone_rate` | 难度 3 的 change 任务已完成里程碑 / 所需里程碑；只检查报价存在、目标状态达成和结果被查询，不代表通用 Planner 质量 |
| `unfounded_argument_rate` | 无来源依据的调用数 / 实际检查过参数来源的调用数；L1 拒绝轨迹另计未评分调用，不算零幻觉 |

零分母为 `null` 并给出原因。自然语言 `text` 未做语义评判，只核对结构化 `facts`；清洗通过率不等于独立人工审核精度，参数来源检查也不是完整幻觉检测。

## 六个工具

| 工具 | 参数 | 状态影响 |
| --- | --- | --- |
| `get_order` | `order_id` | 读取订单 |
| `get_policy` | `order_id` | 读取换货规则与订单当前资格 |
| `check_inventory` | `sku`, `quantity` | 查看可用库存，不预留 |
| `quote_change` | `order_id`, `target_sku`, `quantity` | 创建服务端报价，绑定订单版本；不检查或预留库存 |
| `apply_change` | `order_id`, `quote_id`, `idempotency_key` | 重检状态、版本和库存；原子更新订单、库存、报价与请求记录 |
| `get_change` | `change_id` | 查询已提交的变更 |

报价创建也会改变报价账本；真正修改订单与库存的是 `apply_change`。相同幂等键和载荷返回原变更，不重复扣库；同键不同载荷被拒绝。报价必须来自当前模拟器，不接受客户端自行提供费用。

固定样例 `ORD-001` 从两件 A 换成两件 B：价差 1000 分、服务费 200 分、应付 1200 分；成功后库存 A=12/B=1，订单版本=2。金额与库存均为合成测试状态，没有真实支付。

## 关键保障与边界

- 严格校验必填字段、未知字段、类型、标识符和数量范围；`true` 不当成整数，字符串数量不自动转换。
- 工具名走固定白名单；不使用 `eval`，不执行任意模型代码。
- 每个实例持有独立状态；外部输入、响应、snapshot、trace 与 schema 均避免可变对象别名污染。
- 同实例的调用由 `RLock` 串行化；在状态副本上操作，成功才整体提交。没有持久化、跨进程事务或崩溃恢复保证。
- 支持 `timeout_before`、`unavailable`、`internal_error`、`timeout_after_commit` 四类确定性注入。模拟超时不等于实现了真实网络/线程硬超时。
- Day 2 `Sandbox` 的 `max_calls` 默认 32；Day 3 任务固定最多 16 次调用、40 个事件和一次策略重试。非法调用也消耗预算，预算耗尽后不再执行或增加 trace。沙箱本身不自动重试。
- `quote_change` 只报价，库存门禁位于 `apply_change`。报价不带墙钟 TTL；其失效条件是订单版本变化或已被消费。
- 幂等保证仅存在于该模拟器会话；这不是生产订单、账户鉴权或多租户服务。

## 可追溯的运行记录

Day 4 开发归档使用 `.venv/Scripts/python.exe scripts/record_day4.py --allow-dirty`，记录源码快照和真实退出码。正式归档使用同命令但不加 `--allow-dirty`，要求干净源码；覆盖全套测试、Day 2 演示、Day 3 行为回归、输入准备和骨架检查。Day 3 summary 仅允许源码哈希字段更新，其余行为保持一致。

Day 4 正式流程已完成：代码 A 推送后，[verify_day4_clone.py](scripts/verify_day4_clone.py) 新克隆 A、新建环境、新下载 tokenizer，在干净克隆内归档，并与开发产物逐文件比较。必填参数为 `--code-commit`、`--reference-run`、`--output`、`--ca-bundle`；[实际运行记录](reports/runs/day4-clean-clone/run.json)为 completed/exit 0，11 个产物全部一致，正式运行前后源码未变。详情见 [Day 4 教程](docs/day4_walkthrough.md)。

以下保留 Day 2/3 历史入口：

正式运行前先提交代码，使工作区干净，然后执行：

```powershell
python scripts/record_run.py
```

上面保留 Day 2 的 tests/demo/scaffold 归档入口。Day 3 使用：

```powershell
python scripts/record_day3.py
```

Day 3 归档器运行测试、Day 2 演示回归、离线管线、独立重建、评价 CLI 和骨架检查；比较重建产物哈希及运行前后源码。归档保存源码 SHA、源文件哈希、环境、真实时间、完整命令、逐阶段退出码和 stdout/stderr，实际结果查对应 `run.json`。测试失败、超时或输入在运行中改变时保留失败记录。参数 `--timeout` 控制检查进程的运行时间上限，不是模拟器工具的网络超时。

开发中确需运行未提交代码时，使用 `--allow-dirty`，记录会明确 `working_tree_clean=false`，并保存源文件快照，不能只用旧 HEAD 冒充新代码版本。它会归档非忽略、非 reports 文件；公开前必须检查源文件和输出。不要在运行过程中修改输入。

[实验索引](docs/experiments/README.md) · [原始运行产物](reports/runs/README.md) · [实验模板](docs/templates/experiment.md) · [每日模板](docs/templates/daily.md)

已完成的 [Day 2 正式验证](docs/experiments/20261206T111656111889+0800-day2.md)：基于干净源码提交 `eef1fcc8a1e459302af0dc254e4bac0c1af621e6`，45 项测试、4 个脚本场景和骨架检查全部通过；原始输出、环境和输入哈希均可查看。

## 代码导航

| 位置 | 内容 |
| --- | --- |
| [schema.py](src/agentposttrain/schema.py) | 同源工具 Schema 与严格子集校验器 |
| [errors.py](src/agentposttrain/errors.py) | 结构化公开错误 |
| [sandbox.py](src/agentposttrain/sandbox.py) | 状态、事务、幂等、故障与六个工具 |
| [tasks.py](src/agentposttrain/tasks.py) | 原创任务、严格契约、分组隔离与公开视图 |
| [scripted.py](src/agentposttrain/scripted.py) | reference/no_retry 脚本策略及真实工具轨迹 |
| [replay.py](src/agentposttrain/replay.py) | 从独立状态回放、验证来源与业务目标 |
| [pipeline.py](src/agentposttrain/pipeline.py) | 预声明负对照、三层清洗和四项限定指标 |
| [sft_messages.py](src/agentposttrain/sft_messages.py) | 回放后消息构造、私有信息隔离与偏好审计 |
| [sft_encoding.py](src/agentposttrain/sft_encoding.py) | 官方模板边界、逐回合 labels、padding 与解析 CE 检查 |
| [tokenizer_assets.py](src/agentposttrain/tokenizer_assets.py) | 固定官方资产校验、本地 tokenizer 加载 |
| [runtime.py](src/agentposttrain/runtime.py) | 结构化 Planner、执行门禁、预算及完整失败轨迹 |
| [memory.py](src/agentposttrain/memory.py) | 全历史、滑窗、带来源的确定性状态摘要 |
| [retrieval.py](src/agentposttrain/retrieval.py) | 固定 BGE 编码、54 文档 Top-K 与可信工具过滤 |
| [inference.py](src/agentposttrain/inference.py) | 本地 CUDA 与 HTTP 后端、严格 JSON 和真实调用记录 |
| [model_assets.py](src/agentposttrain/model_assets.py) | 模型文件白名单、版本和逐文件 SHA-256 校验 |
| [interview_algorithms.py](src/agentposttrain/interview_algorithms.py) | Day 5 五组题的六个实现 |
| [test_sandbox.py](tests/test_sandbox.py) | 业务契约与边界测试 |
| [test_demo.py](tests/test_demo.py) | 真实 CLI 退出码与输出保护测试 |
| [数据说明](data/README.md) | Day 3 任务/轨迹合同及后续模型数据要求 |
| [失败案例](docs/bad_cases.md) | 实际发现的问题、修复及边界 |

## 后续路线与完成状态

| 工作 | 状态 |
| --- | --- |
| 六工具受控业务模拟器与异常测试 | 已实现，运行结果见实验索引 |
| 原创合成状态样例 | 已提供；是开发夹具，不是独立测试集 |
| 任务契约、分组隔离、回放清洗及脚本对照 | Day 3 已实现；实际验证与计数见实验索引 |
| 多轮补参和故障恢复 | 固定用户回复；Day 5 新增模型驱动 Planner 与执行器，实际成功率查正式记录 |
| API 合成、BGE 语义去重、LLM Judge | 明确延期，等待模型与运行配置 |
| 真实 Qwen tokenizer 与 SFT 输入编码 | Day 4 正式 146 项测试与新克隆复现通过；人工 review pending |
| 原始 Qwen Instruct 的五组推理对照 | Day 5 实现与配置已提供；实际 GPU 运行状态和结果查正式记录 |
| 本项目 SFT / DPO 训练与对照 | 未运行，无训练权重与训练效果声明 |
| 15–20% 通用语料混合 | 未实现；来源、许可、去重与隔离待确定 |
| BGE 工具检索 | Day 5 实现；6 个可执行工具与 48 个发现阶段干扰文档 |
| GRPO、vLLM 服务与吞吐对照 | 未运行；vLLM 还需兼容 Linux 环境 |

后续训练仍需人工样本审阅、合法 train 偏好数据及训练配置。Day 4 原生 tool_calls 训练输入与 Day 5 JSON 动作协议的适配尚未验证，详见[接口差异](docs/day5_walkthrough.md)。原始 Instruct 的推理结果不能沿用为 SFT/DPO 成绩，也不能把四个 test 偏好差异用于训练。

## 来源与协作

个人学习与工程复现项目，目录、文档和实现使用了 AI 辅助，测试与审查也由 AI 协助完成。维护者需要亲自理解、运行和修改关键代码；不将辅助生成写成独立手写经历。第三方来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
