# AgentPostTrain

面向受控模拟业务的工具调用数据、执行验证与后训练学习项目。

**当前阶段：Day 2 六工具内存沙箱。实际开发日期：2026-12-06。** 已实现有状态工具、严格参数校验、结构化错误、幂等提交、确定性故障注入及测试/日志入口。尚未接入 LLM、合成正式训练集或运行 SFT/DPO/GRPO；测试通过不代表模型工具调用成功率。

## 先运行，再阅读

仅使用 Python 标准库和 Git，无需 GPU、API Key 或安装模型依赖。当前实测解释器为 Python 3.14.6；源码以 Python 3.11+ 语法为基线，其他解释器版本尚未逐一验证。

在仓库根目录运行：

```powershell
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/demo_sandbox.py
python scripts/show_tools.py
```

- 测试核对参数边界、状态变化、事务回滚、深拷贝、幂等和同实例并发。
- 演示输出四个脚本驱动的合成场景：正常六工具链、缺参后脚本补参、提交后响应丢失及同键恢复、缺货拒绝。
- Schema 命令输出六个工具的实际参数定义，不调用模型。
- 每条命令后可用 `$LASTEXITCODE` 查看退出码。演示与测试失败会返回非零。

循序讲解、手算例子和九个面试追问见 **[Day 2 实现讲解](docs/day2_walkthrough.md)**。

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
- `max_calls` 默认 32；非法调用也消耗预算，预算耗尽后不再执行或增加 trace。没有自动重试循环，演示只显式重试一次。
- `quote_change` 只报价，库存门禁位于 `apply_change`。报价不带墙钟 TTL；其失效条件是订单版本变化或已被消费。
- 幂等保证仅存在于该模拟器会话；这不是生产订单、账户鉴权或多租户服务。

## 可追溯的运行记录

正式运行前先提交代码，使工作区干净，然后执行：

```powershell
python scripts/record_run.py
```

它依次运行测试、四场景演示、骨架检查，保存到新的 `reports/runs/<run_id>/`：源码 SHA、源文件哈希、样例哈希、环境、真实时间、完整命令、逐阶段退出码、stdout/stderr。测试失败、超时或输入在运行中改变时，整次检查返回非零并保留记录。参数 `--timeout` 控制每个检查进程的运行时间上限。

开发中确需运行未提交代码时，使用 `--allow-dirty`，记录会明确 `working_tree_clean=false`，并保存源文件快照，不能只用旧 HEAD 冒充新代码版本。它会归档非忽略、非 reports 文件；公开前必须检查源文件和输出。不要在运行过程中修改输入。

[实验索引](docs/experiments/README.md) · [原始运行产物](reports/runs/README.md) · [实验模板](docs/templates/experiment.md) · [每日模板](docs/templates/daily.md)

已完成的 [Day 2 正式验证](docs/experiments/20261206T111656111889+0800-day2.md)：基于干净源码提交 `eef1fcc8a1e459302af0dc254e4bac0c1af621e6`，45 项测试、4 个脚本场景和骨架检查全部通过；原始输出、环境和输入哈希均可查看。

## 代码导航

| 位置 | 内容 |
| --- | --- |
| [schema.py](src/agentposttrain/schema.py) | 同源工具 Schema 与严格子集校验器 |
| [errors.py](src/agentposttrain/errors.py) | 结构化公开错误 |
| [sandbox.py](src/agentposttrain/sandbox.py) | 状态、事务、幂等、故障与六个工具 |
| [test_sandbox.py](tests/test_sandbox.py) | 业务契约与边界测试 |
| [test_demo.py](tests/test_demo.py) | 真实 CLI 退出码与输出保护测试 |
| [数据说明](data/README.md) | 合成样例与后续训练/验证/测试隔离计划 |
| [失败案例](docs/bad_cases.md) | 实际发现的问题、修复及边界 |

## 后续路线与完成状态

| 工作 | 状态 |
| --- | --- |
| 六工具受控业务模拟器与异常测试 | 已实现，运行结果见实验索引 |
| 原创合成状态样例 | 已提供；是开发夹具，不是独立测试集 |
| 用户模拟器/模型驱动的多轮澄清与 Planner | 未实现；当前补参和重试由脚本完成 |
| 正式训练/验证/测试场景集与数据清洗 | 未完成 |
| Base / SFT / DPO 对比 | 未运行 |
| GRPO、工具检索、vLLM 服务 | 后续扩展 |

下一步先固定独立场景与判分协议，再接入模型基线；当前六工具单测不能冒充 200 条模型评测。Qwen 模型 ID、规模、revision、精度与运行环境仍待选定。扩展到更多工具前，应先完成可复查的最小模型评测闭环。

## 来源与协作

个人学习与工程复现项目，目录、文档和实现使用了 AI 辅助，测试与审查也由 AI 协助完成。维护者需要亲自理解、运行和修改关键代码；不将辅助生成写成独立手写经历。第三方来源与许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
