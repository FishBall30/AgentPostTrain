# Day 5 独立证据审计合同

实际编写与执行日期：2026-12-10。入口为 [audit_day5_evidence.py](../scripts/audit_day5_evidence.py)。对正式 run `20261210T225753216064+0800-day5` 的[本次审计](../reports/runs/day5-evidence-audit/audit_result.json)已执行完成，**13/13 检查通过、退出 0**。代码 A 为 `466b946ade1f26bbd496d60df194062f68ebd56b`，完整上下文见[正式实验](experiments/20261210T225753216064+0800-day5.md)。通过的是证据一致性检查，五组模型任务成功率仍各为 0/12。

## 入口与输出

```powershell
.venv/Scripts/python.exe scripts/audit_day5_evidence.py --run reports/runs/<实际正式Day5目录>/run.json --output reports/runs/<新的审计目录>
```

`--run` 接收正式 `record_day5.py` 的 `run.json` 或所在目录。`--output` 必须不存在，且不能位于被审计输入目录内。每次使用新目录，不覆写前次失败。加载失败或检查失败也保存错误；正常审计全部通过返回 0，有失败返回 1，非法 CLI/已存在输出目录返回 2。

输出包含 `audit_result.json`、本次审计脚本副本，以及成功重新回放的每组 `*.recomputed.json`。运行者应另外归档实际命令、stdout/stderr 与退出码。本脚本不调用网络，不克隆仓库，不运行 BGE/Qwen forward，不训练模型，不自动签署人工审核。

## 十三项检查

| 检查 | 独立核对的证据与判据 |
| --- | --- |
| 1. 正式身份 | completed/exit 0、运行前 clean、源码未变、完整 test/limit=0、非 checks-only；模型推理为真，SFT/vLLM 声明为假；开始结束时间可解析 |
| 2. 源码 A | source manifest 集合等于 Git A 的非 reports 树；逐个 `git show A:path` 重算 SHA256。当前代码、测试、JSON 配置/清单和锁文件必须仍与 A 一致 |
| 3. 全部产物 | 实际产物集合、每个文件 SHA256 与正式清单相符；不只检查几个好看的结果文件 |
| 4. 步骤与原始输出 | 规定步骤齐全；真实退出码与预期一致；从 unittest stderr 提取测试数和 OK；核对 Day 2 四场景、scaffold；Windows 的 vLLM 阻塞应为退出 3 且 server_started=false |
| 5. Day 3 回归 | 历史字节未变；13 个非 summary 文件一致；summary 行为相同且新源码哈希符合 A |
| 6. Day 4 回归 | 十一个准备产物逐字节与历史版本相同 |
| 7. 模型资产与 CUDA | Qwen/BGE 固定 ID、revision、许可、manifest hash 与逐文件 hash 一致；本地资产存在则实际读取核验；Qwen metadata 确认 CUDA/BF16/loaded，不把未加载的错误日志当模型实验 |
| 8. 五组完整任务 | 固定 Day 3 来源及分组；五个 arm 每组完整十二个 test 任务，一任务一次，无缺失、重复或挑最好；episode 与轨迹一致 |
| 9. 回放与指标 | 对全部六十条轨迹重新执行已有业务 replay；不用 pipeline.aggregate，独立重算总体/split/family 分子分母，与保存评价和汇总比较；失败保留在分母 |
| 10. 原始生成与用量 | 每次 backend 调用绑定真实 request hash；成功输出必须为严格 JSON 对象且与 action 一致；失败原文不被修好后算成功；用量、停止原因和延迟汇总重新计算 |
| 11. 消息时序与私有隔离 | 每次请求按公开初始输入、此前实际用户回复、工具观察、模型公开动作、计划状态及确定性摘要重建；schema 必须同源。不会用字符串 `goal` 黑名单误判合法计划字段 |
| 12. 检索几何 | 54 文档/6 可执行/48 discovery-only；保存目录和查询向量必须有限且单位范数；独立点积、稳定排序、Top-K、过滤和 Recall 重算，不补齐漏召回工具 |
| 13. 输入未变 | 审计前后输入运行目录字节完全一致 |

源码 A 的全部文档也核对 Git blob。结果提交 B 可以更新 README/docs，因此审计列出当前非执行文档差异，不将它们冒充运行时字节；可执行输入变动仍使检查失败。只有源码身份检查通过后才导入项目的业务 replay、任务校验和工具 Schema。

## 本次实际执行

实际开始 `2026-12-10T23:01:36.758167+08:00`，结束 `2026-12-10T23:01:44.759415+08:00`，约 8.00 秒。通过 Python `subprocess.run(capture_output=True, timeout=300)` 执行以下命令，完成后将原始 [stdout.txt](../reports/runs/day5-evidence-audit/stdout.txt) 和 [stderr.txt](../reports/runs/day5-evidence-audit/stderr.txt)写入审计目录；分别为 507 和 0 字节。该输出目录已经存在，不能直接重跑覆盖：

```powershell
.venv/Scripts/python.exe -B scripts/audit_day5_evidence.py --run reports/runs/20261210T225753216064+0800-day5/run.json --output reports/runs/day5-evidence-audit
```

[audit_result.json](../reports/runs/day5-evidence-audit/audit_result.json)逐项保存上表十三项的 `passed=true` 与明细：99 个源码 Git blob、115 个产物、七步骤和 245 项测试、Day 3 的 13 文件与 summary、Day 4 的 11 文件均核对通过；本机实际读取了 Qwen 九文件和 BGE 七文件核验散列。

五组每组十二个 test 任务，共六十次尝试，没有遗漏失败；重新回放后五组严格成功仍各为 0/12。核对 116 次模型调用的原始输出和用量汇总，保留 33 个非法 JSON 输出；输入合计 160,779 tokens、生成合计 4,005 tokens。116 次消息按实际时序精确重建；阶段约束通过 AST 读取 `PHASE_INSTRUCTIONS` 字面量并按公开 phase/planner 分支选择，没有导入 runtime 自证。检索独立重算 512 维保存向量的点积与排序，包括十二条固定查询及二十六条 episode 查询；固定查询 Recall@6 为 12/12。输入在审计前后未变。

本次没有网络、模型 forward、训练或重新克隆。正式推理本身的[新克隆记录](../reports/runs/day5-clean-clone/run.json)另行保存；使用新环境和复用后重新验哈希的资产，不与本次审计混称为第二次 GPU 推理。

## 真实边界

这是一份独立编排与计算的工程审计，不是完全独立重写的业务判分器：**业务 replay 复用项目实现**，其哈希必须绑定 A；指标聚合、消息时序、检索点积、资产与 Git 字节核验由审计脚本分别实现。它不调用 runtime、memory、retrieval 或 pipeline 的生成/汇总函数来证明这些函数正确。

消息核对采用正向来源重建。允许的计划 `goal` 来自本次模型公开输出；初始用户输入只来自 task.visible，用户补参只有实际事件出现后才能进入后续请求。模型猜出的文本与执行器泄漏隐藏目标是不同问题；不能靠扫到某个字符串就下泄漏结论。自然语言真假与语义安全不在该审计的完整覆盖范围内。

检索必须保存真实 `query_vector`；缺少该字段就失败，不能临时重新编码后声称复核了原始向量。向量排名一致也不证明生产检索效果：十二个检索问题是原创小型检查，不是外部泛化基准；五十四份文档不等于五十四个可执行工具。

GPU 原始输出与日志哈希一致，不等于重新推理得到相同文本；本审计不验证跨驱动逐位复现。token 用量在这里核对记录的整数合同与汇总，没有重新 tokenizer 计数。模型、输入资产不在本机时，记录本地不可复核范围，不将其填写成已读取通过。自动检查与 AI 审查均不能代替维护者的人工训练样本审核。
