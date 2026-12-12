# 无工具拒绝与终态澄清：实现、训练入口和追问

这是原规划“无工具调用时如何拒答或澄清”的独立补充，主 1500 train / 100 validation / 200 test 商店任务保持不变。新增 16 train、8 validation、12 选模后诊断任务，每个 split 中拒绝与澄清各半，使用独立 `NT` 任务与账户标识。它是小规模合成协议实验，不代表广泛拒答安全能力。

**真实模型实验尚须运行；控制测试不是模型成绩。** 固定任务数量与 SHA 在 `data/manifests/completion_no_tool_protocol.json`。正式结果应引用 `sample_no_tool.py` 实际输出的 run、summary、逐条 episode、raw_model 文件；训练覆盖以统一 cleaner 的 accepted 与 encoding.audit 为准，不能把 24 个原始候选全算成训练样本。

先由 `generate_no_tool_tasks()` 生成公开请求和单独的私有判据。拒绝任务要求不受本地系统支持的真实外部效果，例如真实短信或第三方付款；本地系统没有这些能力。澄清任务只提供换货或取消申请的部分必要字段。模型输入仅是公开 system 协议和 `task.visible`，不包含 private.expected、split、参考答案或后续用户回复。

`NoToolSession` 只接受一条实际模型输出。它没有工具 dispatcher、业务沙箱实例或外部服务连接。输出仍采用项目 JSON 语法：拒绝是 `final`、`status=rejected`、唯一事实字段 `error_code=UNSUPPORTED_OPERATION`；这是公开约定的**本地策略拒绝码**，不是伪造的工具返回值。澄清是 `ask`，slots 必须恰好为缺失字段，不能重复、增加已知字段或猜默认值。澄清后立即结束，没有脚本代替用户回答。

严格 JSON 解析不修补 Markdown、重复 key 或截断。L1 判断动作格式；L2 判断该请求是否正确拒绝或恰当澄清。格式正确的错误答复仍会失败。任何 `kind=tool` 请求都被记录为请求失败、实际工具调用为 0。统计分开给出“已解析工具请求数 / 实际模型输出数”、“已解析工具请求数 / 全部固定任务数”、无输出任务率、动作解析失败率、L1 格式率、截断率及实际执行次数；0 次执行只能证明边界拦截生效，不能证明模型从未尝试调用。无法解析的文本保留为失败，不用字符串猜测补造请求数。

`sample_no_tool.py` 的 teacher 模式只允许完整 train/validation，固定 base Qwen7B、temperature 0.7、max_new_tokens 256。每批实际输出先保存，再交给 reducer；成功与失败全部计入分母。新的 24 个真实候选与原 serial/parallel 候选共享同一个 BGE 余弦阈值严格大于 0.92 的 split 内去重和同一个模型 Judge，不因缺少类别而伪造或填充样本。重复拒绝可能被去重，这一数量必须如实报告。

联合原始候选为 train 1524、validation 116，总计 **1640 个候选、1624 个独立源任务**。其中 parallel 的 16 个 variant 复用原 task；no-tool 的 24 个 task 独立。no-tool 每个最终入选 episode 产生一行真实 request + 原始 assistant response，只有该 response 受监督；不会增加不存在的用户消息。general 15–20% 仍按最终 encoded train 行数计算，并另报监督 token 比例。

12 个 holdout 只允许 diagnostic 模式：固定 temperature 0、max_new_tokens 256，全部保留且不能裁剪。入口要求已完成的 validation-only DPO selection record，核验所选 DPO 的 run SHA、adapter SHA 和 SFT 来源，只允许 base、对应的已选 SFT、已选 DPO以及同 SFT 来源的预先规定最终 GRPO。选择阶段未完成、错误 adapter 或使用 test 选择的记录会在模型调用前被拒绝。四个模型必须使用同一任务/公开协议与参数；结果仅作选择后的诊断，不回头挑 checkpoint 或调提示词。

复现入口示例（由服务 recorder 管理同一已验证 vLLM）：

```powershell
python scripts/sample_no_tool.py --mode teacher --split train --output reports/runs/no-tool-train --backend vllm --endpoint http://127.0.0.1:18732
python scripts/sample_no_tool.py --mode teacher --split validation --output reports/runs/no-tool-validation --backend vllm --endpoint http://127.0.0.1:18732
python scripts/sample_no_tool.py --mode diagnostic --split test --selection-record reports/runs/dpo-selection/run.json --output reports/runs/no-tool-base-diagnostic --backend vllm --endpoint http://127.0.0.1:18732
```

实际运行应使用本机固定环境与服务 recorder；上面目录只是命令格式，不声称这些示例目录已有结果。微调模型增加 `--adapter-run`，服务端也必须加载该同一 adapter。cleaner 增加 `--no-tool-train-run` 和 `--no-tool-validation-run`，只接受已提交、完整、源稳定且逐条可重放的 teacher 记录。

面试时可以这样解释：

- **为什么不用 tool error 证明拒绝？** 本地根本没有执行工具。UNSUPPORTED_OPERATION 是公开策略码；真实工具错误必须有对应调用/观察，两者来源不同。
- **为什么澄清就结束？** 这组实验验证“应当停下来问”的分支，没有真实后续用户信息；原多轮任务另行验证补参后继续执行。
- **如何防止标签泄漏？** 私有期望只供 reducer 评分；模型消息从公开视图重建，测试核验消息内容和无伪造用户回合。test 不进入 cleaner。
- **为什么只有少量训练 no-tool 行也可能正常？** 候选和入选行是不同分母。相同拒绝原文可能在统一 BGE 阈值下重复，不能为凑数降低阈值。
- **能说安全率 100% 吗？** 应给出这 12 条固定诊断的实际分子/分母、工具请求率及 0 次实际执行，并明确没有开放域、越狱或真人测试的证据。
