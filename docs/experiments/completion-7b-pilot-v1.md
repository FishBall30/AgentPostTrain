# 真实 7B 多回合 train pilot v1

本次是训练侧开发探针，不是冻结的 200 条 test，也没有项目 SFT/DPO 参数更新。代码 A 为 `517b056a78da617da78eba109ebaf2f1422f5dd7`。实际 UTC+08 时间为 2026-12-12 00:25:28–00:31:28，完整记录见 [run.json](../../reports/runs/completion-7b-pilot-v1/run.json)。原始模型、任务、源文件和服务五个文件的身份都随记录保存，运行前源码干净、运行期间源码未变。

本机 RTX 5070 Ti Laptop 12 GB，固定官方 Qwen2.5-7B-Instruct、NF4/BF16、社区 Windows vLLM raw-token API。13 个 train family 各一条，temperature=0，full memory、256 新 token 上限、无 prefix cache；驱动当时按静态批次迭代。服务启动等待 120.469 秒，19 批真实生成合计约 175.409 秒，输入累计 91,961 tokens、输出 1,816 tokens。这是包含重复上下文的请求用量，不能称 91,961 个唯一训练 token。

| 观察 | 实际结果与分母 |
| --- | --- |
| 严格任务成功 | 6/13；全部失败仍在分母 |
| 模型 / 工具 | 47 次真实模型输出，32 次实际 Sandbox 调用 |
| 工具结构 | 34/34 已被识别为工具动作的候选通过 schema；非法 kind 不在此旧分母，不能称所有输出 100% 合法 |
| 参数来源 | 2/34 已通过 schema 的调用候选含无来源参数，被执行前拒绝 |
| 计划业务里程碑 | 31/43；这是任务合同步骤覆盖，不是模型 Planner 的最优性 |
| 记忆触发 | full 模式无窗口淘汰和摘要注入，不据此推断记忆收益 |

成功 family 是订单查询、物流查询、缺订单号补参、换货确认、换货通知和取消通知。失败包括把工具名放进 kind、最终事实不完整、参数无来源、取消缺参后未完成、报错恢复未完成与意图切换未完成。可从 [sampling/summary.json](../../reports/runs/completion-7b-pilot-v1/sampling/summary.json) 定位到对应原始压缩 episode；没有修复 JSON 后重算成功。

此后仅用 train 侧证据改进采样调度和证据门禁，固定新的指代输入与 24 条通用锚点。下一探针同时改变连续补位、prefix cache 和指代文本，必须作为新配置报告，不能宣称单变量因果加速。1500 正式 teacher 的温度 0.7 与本探针不同；全部 200 test 仍保留至模型与配置选定后。
