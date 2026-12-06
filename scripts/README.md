# 运行入口

在仓库根目录，Python 3.11+（本次实际验证 3.14.6）与 Git 即可运行；仅标准库，无需模型或 API。

| 命令 | 实际用途 |
| --- | --- |
| `python scripts/check_scaffold.py` | 骨架、模板、文档链接和忽略规则 |
| `python scripts/show_tools.py` | 导出六个工具的真实 Schema |
| `python scripts/demo_sandbox.py` | 四个脚本驱动的合成场景及完整 trace |
| `python -m unittest discover -s tests -p 'test_*.py' -v` | 业务契约与 CLI 测试 |
| `python scripts/record_run.py` | 干净源码版本上的 tests/demo/scaffold 归档 |
| `python scripts/run_day3.py --output <新目录>` | 生成离线任务、reference/负对照，清洗并评价 reference/no_retry |
| `python scripts/eval_agent.py --tasks <任务JSONL> --candidates <候选JSONL> --output <新目录>` | 从独立初始状态回放外部候选，每任务必须恰有一次候选 |
| `python scripts/record_day3.py` | Day 3 的版本、命令、输出与检查证据归档 |

`demo_sandbox.py --output <新文件路径>` 拒绝覆盖已有文件；`--fixture` 可指定严格合法的合成状态。演示断言针对默认样例，更换状态可能合理地导致检查不通过。

`record_run.py --allow-dirty` 明确保存开发期状态和输入快照；普通正式记录要求先提交代码。`--timeout 120` 为每个检查进程的时间上限，不是模拟器工具的网络超时设置。原始输出由子进程真实生成，失败与非零退出码不被覆盖。

Day 3 在仓库根目录的生成命令：

```powershell
python scripts/run_day3.py --output reports/runs/day3-manual --seed 20261206 --variants-per-family 4
```

输出路径必须尚不存在；再次运行换一个新目录，保留历史产物。`--output` 必填；seed 默认 20261206，每族变体默认 4（9 族共 36 任务），支持 1–100。生成的是确定性原创任务和脚本轨迹，不调用 LLM。

| 产物 | 用途 |
| --- | --- |
| `tasks.private.jsonl` / `tasks.public.jsonl` | 完整任务与公开输入；public 文件的 task_id 是外层关联键，策略只接 input |
| `split_manifest.json` | task/family/template/group/split 与种子 |
| `raw_candidates.jsonl` / `control_manifest.jsonl` | 原始候选与预先声明的保留/拒绝标签 |
| `decisions.jsonl` | 每候选实际判分、拒绝层次与原因 |
| `accepted_train.jsonl` / `accepted_validation.jsonl` / `accepted_test.jsonl` | 按 split 分开的通过候选；不是模型 SFT 格式 |
| `reference.trajectories.jsonl` / `no_retry.trajectories.jsonl` | 每任务一次的两种脚本尝试 |
| `reference.evaluation.jsonl` / `no_retry.evaluation.jsonl` | 两种策略逐任务结果 |
| `summary.json` | 实际配置、清洗漏斗、负对照检查和四指标汇总 |

`run_day3.py` 正常结束且预声明对照吻合时退出 0；对照被拒绝的层次不符合预声明时退出 1；输入/配置/写出异常等退出 2，失败不被改写为成功。

`eval_agent.py` 的 `--tasks`、`--candidates`、`--output` 都必填。任务和候选通过 JSONL 输入；每个任务必须恰有一个预选候选，不允许缺任务、重复尝试后挑最好或引用未知任务。输入文件/关联约束等错误以非零退出（2）报告；合法评价中某些任务失败仍是有效实验，退出 0，成败要读逐任务结果与指标。命令名中的 agent 不表示已接入模型。

上述生成成功后，可用真实产物重新评价：

```powershell
python scripts/eval_agent.py --tasks reports/runs/day3-manual/tasks.private.jsonl --candidates reports/runs/day3-manual/reference.trajectories.jsonl --output reports/runs/day3-manual-eval
```

评价输出为 `results.jsonl` 和 `summary.json`，并记录两个输入文件的 SHA-256。不要把多候选 `raw_candidates.jsonl` 直接作为“每任务一次”的输入。

`record_day3.py` 同样支持 `--allow-dirty` 与 `--timeout`（默认每检查进程 120 秒），运行 tests、Day 2 demo、pipeline、rebuild、eval_cli、scaffold，检查独立重建哈希与源码未变。正式记录先提交代码保持工作区干净；开发记录明确标记 dirty 并保留快照。不要先填预计测试数量、清洗计数或成功率，实际运行后再引用[实验索引](../docs/experiments/README.md)。

API、BGE、Judge、Qwen baseline 与 SFT/DPO/GRPO 均已延期，当前没有训练入口。任务、回放和四指标的限制见 [Day 3 教程](../docs/day3_walkthrough.md)。
