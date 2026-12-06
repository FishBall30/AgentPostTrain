# AgentPostTrain

面向受控模拟业务的工具调用数据、执行验证与后训练学习项目。

**当前阶段：Day 3 离线任务、轨迹回放、清洗与脚本策略对照。实际开发日期：2026-12-06。** 在 Day 2 六工具内存沙箱上增加原创任务集、公开/私有信息隔离、真实工具回放和预先声明的负对照。按当前选择，API、BGE、LLM Judge、Qwen 基线及 SFT/DPO/GRPO 模型实验均留待配置；本阶段不调用模型。实现状态与实际验证结果分开，运行结果见[实验索引](docs/experiments/README.md)。

## Day 3 实际结果

[正式实验](docs/experiments/20261206T123429164852+0800-day3.md)绑定干净代码 A `ec3250333565395d7c4a410ab786e709bcc01b1e`：93 项测试通过，Day 2 回归通过；14 个产物在独立重建和全新 GitHub 克隆中逐文件哈希一致。

36 个原创任务形成 220 个参考/负对照候选；L1 拒绝 28，L2 拒绝 120，精确去重 36，保留 36（每 split 12）。脚本 reference 严格成功 36/36，no_retry 为 32/36；test 分别 12/12、8/12。保留故障失败与原始观察，**不是 LLM 成绩或人工审核清洗精度**。完整分母及局限见实验报告。

## 先运行，再阅读

仅使用 Python 标准库和 Git，无需 GPU、API Key 或安装模型依赖。当前实测解释器为 Python 3.14.6；源码以 Python 3.11+ 语法为基线，其他解释器版本尚未逐一验证。

先进入仓库根目录。本机路径如下，其他机器替换为实际克隆目录；无需另建模型环境：

```powershell
Set-Location D:\learning\interview_prep\projects\AgentPostTrain
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/demo_sandbox.py
python scripts/show_tools.py
```

- 测试核对参数边界、状态变化、事务回滚、深拷贝、幂等和同实例并发。
- 演示输出四个脚本驱动的合成场景：正常六工具链、缺参后脚本补参、提交后响应丢失及同键恢复、缺货拒绝。
- Schema 命令输出六个工具的实际参数定义，不调用模型。
- 每条命令后可用 `$LASTEXITCODE` 查看退出码。演示与测试失败会返回非零。

Day 3 离线管线入口如下，`--output` 必填，使用尚不存在的目录：

```powershell
python scripts/run_day3.py --output reports/runs/day3-manual --seed 20261206 --variants-per-family 4
```

它生成任务、脚本候选及声明过的负对照，执行回放清洗，并分别评价 `reference` 与 `no_retry` 每任务一次的尝试。默认配置为 **9 个语义场景族 × 4 个变体 = 36 个任务**，三个 split 和三种难度各 12 个任务；这些是生成配置，不是预填的运行成绩。候选数量、清洗计数、错误和指标均以实际产物为准。

循序讲解见 **[Day 3 离线实现讲解](docs/day3_walkthrough.md)**；六工具手算例子和工程边界见 [Day 2 实现讲解](docs/day2_walkthrough.md)。完整入口与参数见 [scripts/README.md](scripts/README.md)。

## Day 3 的任务、清洗与评价

每个任务有独立合成订单和库存。策略只得到用户指令、意图、已知槽位、幂等键和工具定义；评测器持有初始状态、故障、预先固定的用户回复及目标。缺参时明确询问，收到匹配回复才继续，未收到回复时保留澄清结果。所有工具 observation 来自实际沙箱调用，不由脚本伪造成功文本。`reference` 有一次受控重试，`no_retry` 不重试；二者均为脚本策略。

训练、验证、测试按整个 family/template/group 隔离，同族变体不跨集合。当前只有九个人工设计场景族，不能据此声称统计独立的泛化性能。默认 36 个任务不是原计划的 1,500–2,000 条模型合成轨迹或 200 条独立模型测试。

清洗依次执行 L1 结构/工具 Schema 检查、L2 从独立初始状态实际回放并验证返回/参数来源/最终状态/结构化事实、L3 **同一任务的精确轨迹去重**。负对照包括精确重复、虚构 observation、错误 final facts、错误状态哈希、未知工具和猜造报价 ID；它们明确标为人为构造，不冒充自然发生的模型失败。通过的候选按 split 分别导出，train 的 event 轨迹还不是可直接训练的 SFT/token-label 格式。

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
| 多轮补参和故障恢复 | 固定回复与脚本策略；没有模型驱动的用户模拟器或 Planner |
| API 合成、BGE 语义去重、LLM Judge | 明确延期，等待模型与运行配置 |
| Qwen Base / SFT / DPO 对比 | 未运行；accepted events 尚非模型训练格式 |
| GRPO、工具检索、vLLM 服务 | 后续扩展 |

下一步亲手阅读和复现离线数据与判分链路，再配置真实模型基线。模型 ID、规模、revision、聊天模板、精度、预算与运行环境仍待选定；接入后重新验证实际原始输出、失败率和数据隔离，不将脚本结果沿用成模型成绩。

## 来源与协作

个人学习与工程复现项目，目录、文档和实现使用了 AI 辅助，测试与审查也由 AI 协助完成。维护者需要亲自理解、运行和修改关键代码；不将辅助生成写成独立手写经历。第三方来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
