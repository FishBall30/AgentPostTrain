# 运行入口

## Day 5 入口

- `setup_day5.py`：独立CUDA环境、官方wheel锁与实际GPU探针；安装日志保留。
- `fetch_day5_models.py`：固定官方Qwen/BGE资产，验证Git blob/LFS SHA并生成或核对清单。正常复现不加`--resolve-manifests`。
- `download_day5_ranges.py --asset qwen|torch`：可选有界分块下载；`--resume-run <已结束run.json>`仅复用再次校验的完成块，`--deadline-seconds`显式限定总时长，失败/部分下载不删除。
- `run_day5.py --output <新目录>`：真实Qwen/BGE推理与五组消融；`--backend http --base-url <地址>`可连接已有兼容服务，默认本地CUDA。`--split train --limit 3`仅开发连通性检查。
- `record_day5.py`：完整测试、Day2演示、Day3/4回归、平台前置检查和真实推理，保留源码与输出哈希。`--allow-dirty`归档开发源快照；`--checks-only`明确不运行模型。
- `serve_day5.py`：Linux vLLM命令/启动入口；Windows明确退出3，表示平台阻塞。
- `verify_day5_clone.py --code-commit <完整SHA> --output <新日志目录>`：远端新克隆、新CUDA环境、固定资产复核与一次完整正式评测，复制真实报告回主仓，拒绝覆盖已有记录。
- `audit_day5_evidence.py --run <正式run.json> --output <新审计目录>`：13项独立编排的证据核对，包括来源、真实回放、指标、消息时序与保存向量的点积重算；不重新生成模型输出。

命令在仓库根目录运行。所有输出使用新目录；模型、wheel、venv不提交，日志与清单提交。详细解释见[Day5教程](../docs/day5_walkthrough.md)。

Day 2/3 入口在仓库根目录使用 Python 与 Git，只有标准库依赖。Day 4 额外使用固定版本的真实 tokenizer，先按[环境说明](../requirements/README.md)建立独立 `.venv` 并获取 8 个分词/配置文件；没有模型权重或 API 调用。

## Day 4 入口

```powershell
.venv/Scripts/python.exe scripts/run_day4.py --output reports/runs/day4-manual
.venv/Scripts/python.exe scripts/record_day4.py
```

输出目录必须是新路径。`run_day4.py` 校验固定上游文件和 tokenizer 哈希，实际回放已接受轨迹，导出三个 split 的公开会话；只有 train 进入 token/labels 数组。`--config`、`--input-manifest`、`--tokenizer-dir` 可显式指定，默认值见脚本帮助；无隐式联网或远端代码加载。合法完成退出 0，校验/写出失败退出 2。

`record_day4.py --allow-dirty` 用于开发验证并保存真实源码快照；正式记录要求干净源码。依次运行完整测试、Day 2 演示、Day 3 回归、Day 4 准备、骨架检查，记录时间、退出码、源码/数据/资产哈希。默认每步 300 秒，可设 `--timeout`（1–1800 秒）。Day 3 的 13 个数据文件必须字节不变；summary 仅允许已验证的新增源码哈希变化。

`verify_day4_clone.py --code-commit <完整已推送A> --reference-run <开发run.json> --output <新报告目录> --ca-bundle <可信CA路径>` 从 GitHub 全新克隆 A，创建新 `.venv`，重新获取并核验 tokenizer，直接在干净克隆执行正式记录，与开发产物逐字节对照。失败也保存真实输出，不覆盖旧记录。详见 [Day 4 教程](../docs/day4_walkthrough.md)。

## Day 2/3 入口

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

以上是 Day 3 历史离线入口，其当时尚无训练入口。后续真实 7B 入口与限制见下文和[补全合同](../docs/completion_contract.md)。

## 真实 7B 补全入口

使用独立 `artifacts/environments/completion-py313-training/Scripts/python.exe`。所有输出目录必须不存在，失败记录不能覆盖；训练入口存在不等于模型已训练。CLI 错误非零，实验任务失败可以作为成功完成的评价记录返回 0，需读取严格任务成功分母。

| 入口 | 作用与边界 |
| --- | --- |
| `record_completion.py --stage checks --output <new>` | 实际单测和 Day 2/3 回归，保留原始 stdout/stderr |
| `record_completion_vllm.py --server-python <verified-runtime> --server-script <frozen-serve_raw.py> --split train --limit 13 --enable-prefix-caching --output <new>` | 启动自己拥有的 loopback 服务、验证身份、运行真实多回合采样、清理自己 PID；不接管已占用端口 |
| 同上 `--limit 0 --chunk-size 100 --temperature 0.7` | 分块采集整个 split，4 episode 连续补位；每批返回原文先落盘；`--offset` 精确续采范围 |
| `clean_completion.py --train-run <chunk> ... --validation-run <chunk> ... --output <new>` | 完整块哈希/实际回放、真实 BGE、模型 Judge、通用混合和官方 tokenizer 编码 |
| `profile_completion_sft.py` / `train_completion_sft.py` | 真实最长 rank32 单步显存门禁 / LF 两 rank×两 LR；要求实际冻结数据，拒用脚本控制凑训练集 |
| `sample_preferences.py` / `train_completion_dpo.py` | 选定 SFT 的 N=4/temp0.8 真实偏好 / TRL DPO 本地路径；LF 指定框架仍需另行实际验证 |
| `run_completion_planner.py` | 新 15 工具五臂框架，默认固定 26 validation；真实模型 plan、逐回合 executor、改口重规划和 exact prompt replay |
| `evaluate_completion_anchors.py` | 固定 24 条客观通用锚点；不用于模型选择 |
| `record_completion_job.py --script <allowed-script> --output <new> -- <job-args>` | 为有界训练/清洗等子进程归档 raw stdout/stderr、源码和真实退出；不会覆盖旧目录 |

`record_completion_vllm.py --operation clean|preferences|planner|anchors -- <job-args>` 可为对应子任务管理同一个真实服务；适配器必须由 `--adapter` 显式绑定，子脚本会核对实际服务 hash。该模式只接受明确允许的入口，不把任意 shell 文本交给系统执行。
