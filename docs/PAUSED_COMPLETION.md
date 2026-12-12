# 2026-12-12 主动暂停与恢复入口

按用户本次明确指令，16:41–16:42（UTC+8）保存成果并暂停。**整体补全未完成，不再启动任何训练、评测或发布。** 两个隐藏监督进程及当前采样/服务的已观察进程树均已退出，18732 无监听；16:42 的实测 GPU 为 0% / 0 MiB。根任务同时负责三项目总进度和临时防休眠 helper 的清理。

## 已完成的真实工作

- 真实 1640 主候选 / 1624 独立源任务，642 个 L2 候选完成实际 BGE 和 Judge；最终训练 24 行、验证 16 行。24 行包含 19 个业务 episode 的 20 行，以及 4 个原创通用行。旧清洗 6 行的负结果保留。
- 四个 SFT 臂均完成两轮、各 6 次更新，选中 rank16 / lr1e-4。N=4 偏好采样完成 91 组 / 364 轨迹 / 1666 次真实输出，得到 22 train / 6 validation 偏好对；73 个同质组没有制造输家。
- DPO 两次资源负尝试、有限数值控制、实际 v4 资源探针均保留。正式 beta0.1-v2 已完成 44 微批、12 更新、两轮，reference 未改变、导出与 best checkpoint12 逐 tensor 相等。偏好验证 loss 0.6575378775596619 是本臂选择指标，不是任务成功率。完成证据已推送于 `8f5107a60b78c6f2a24e03d3011bf3b9ab132d35`，独立 CPU 审计由总项目保存。

详情见[本日日志](daily/2026-12-12-completion.md)、[SFT](experiments/completion-sft-results.md)、[偏好](experiments/completion-preference-results.md)和[内存修订](experiments/completion-memory-layout.md)。

## 此次中断的准确位置

[暂停收据](../reports/runs/completion-user-pause-20261212-v1/pause_receipt.json)记录原始文件 SHA、源身份、已完成任务 ID、未闭合输出和全部剩余索引。

| 当前 beta0.1 验证记录 | 实际数量 |
| --- | ---: |
| 原固定 validation 任务 | 100 |
| 连续持久化 terminal | 47（索引 0–46） |
| 已持久化完整 cohort 中的任务 | 44 |
| 仅 terminal 已完成的尾部任务 | 3（索引 44–46） |
| 终态成功 | 46/47，仅进度遥测，不能用作完整验证成绩 |
| 原始模型批 / 原始输出 | 55 / 220 |
| 有原始输出、尚无终态的索引 | 47、48、49、50 |
| 未完成的固定任务 | 53（索引 47–99） |

先停止等待中的 final chain，再受控终止 post-SFT 子进程树，阻止下一阶段竞态。外层两个 supervisor 实际观察到其直接子进程退出码 1；被终止的内部 sampler 未写下自己的退出码，因此原 `run.json` 的 running/unknown 保留，不改成 completed，也不伪造内部失败码。[进程观察](../reports/runs/completion-user-pause-20261212-v1/processes-after-stop.json)与原停止 stdout 均保留。beta0.2、GRPO 和四模型最终评测均尚未启动。

## 下次恢复的顺序

1. 重新检查本页、暂停收据、实际 Git 状态、所有原文件 SHA 和当前进程；不要因为旧 `run.json` 仍为 running 就认为进程还活着。不要直接重跑旧自动链：其既有输出目录已占用。
2. 保留全部 47 个终态，包括失败任务。对原索引 47–99 建立新的、有明确来源的恢复 run，保持同一 beta0.1 适配器、任务顺序与推理合同。47–50 的旧未闭合 raw 作为中断尝试保留，不挑选最好响应。恢复所用不同缓存历史和进程不保证逐 token 等同未中断运行。
3. **先完成有界恢复实现和审查，再调用模型。** 当前 DPO selector 要求一份完整 100 条验证；需要显式认证本次用户暂停、联合原 47 终态和新 53 终态、核对固定任务各一次及源码/适配器/协议，并重算统一分母。现有 `historical_replay` 的旧 turn-interruption receipt 类型不应冒称适用于本次已知主动停止。不得将 47 条包装成完整 100。
4. 然后继续原矩阵：beta0.2 同 22/6 对、两轮；其完整 100 validation；DPO 选择；真实 8 步 GRPO；Base/SFT/DPO/GRPO 各 200 主测试、24 通用锚点、12 no-tool；五框架各 26 validation；选定 DPO 的实际适配器 vLLM 吞吐。两臂跨 beta 以完整任务验证结果选择，不比较缩放不同的 DPO loss。
5. GPU 链全部完成并确认进程退出后，明确交还总任务，供 EmbodiedData-AutoPipe 的 55,000 帧工作使用。随后才整合下面的交付 staging、运行最终检查、提交结果、真实发布并下载校验 LoRA 资产。

## 已准备但尚未合入或执行的交付工作

这些是开发成果，**不是未来模型实验已经完成的证据**。暂停时没有把 staging 合入生产源码。

- `artifacts/completion-portable-data-work/delivery_manifest.json`：6 个文件候选；公开 24/16 编码行已实际重建出全部 7 个相同 SHA 的 Arrow 文件，作者 7 项 CPU 控制和所有者审查已分别公开。尚未生产合并；将来新训练须新 SFT resource-v3 profile，不能拿旧 profile 授权新源。
- `artifacts/completion-final-docs-work/completion_reproduction.md`：新 checkout 相对路径复现文档草稿。`test_dpo_allocator.py` 草稿只补可选依赖缺失时的测试发现 guard，数学测试体不变；尚未合入或实际执行该候选。
- `artifacts/completion-detached-launches/assemble_agent_results.py`：已记录合成 schema CPU 控制的最终汇总器；实际最终汇总尚未运行。未来先按原 master SHA 原字节公开 throughput config 到 `reports/runs/completion-agent-final-gpu-chain-v1/throughput_config.json`，若恢复采用新 master 路径，须明确更新绑定与控制，不能硬套旧路径。
- `assemble_three_cases.py`：固定训练前的选例规则；实际旧验证读取和 7 项 CPU 控制已记录，最终 200 test 案例尚未抽取。`plot_agent_completion.py`、`build_agent_delivery.py` 只是预备生成器，未来真实输入才可生成图、README、面板与需求表。
- `package_selected_adapter.py`：尚未打包、发布或下载校验。暂停前只读审阅发现需要补强 `completion_results.inputs_sha256` 与本次 selection/training/test 的绑定及卡片分母检查；该修复、控制均未执行。不得未经修复审阅就发布。只允许所选 LoRA、许可和来源信息，不能打包基座、optimizer、运行环境或秘密。
- 上述 helper 的暂停备份位于[未执行 helper 清单](../reports/runs/completion-user-pause-20261212-v1/unexecuted_helper_manifest.json)，用于下次继续，不作为正式可直接运行的安装路径。

公共审计包由总任务统一放到 `reports/portfolio_delivery/`；不要重复散拷各审计目录。最终 `docs/evidence_reading_guide.md` 应链接包内导读，保持相对路径正确。最终面板、42 项需求对应、PDF、个人闭卷/真人面试状态仍由总任务统一收口。
