# 所选 SFT 的真实 N=4 偏好采样

2026-12-12（Asia/Shanghai）。实际采样目录为 `reports/runs/completion-preferences-n4-v1/completion-preferences-n4-v1-execution/`；外层记录保留本地社区 Windows vLLM 服务身份、所选适配器 SHA、启动和清理日志。它不是基础模型采样，也不是程序拼接的好坏回答。

## 固定预算与真实结果

策略来自四组 SFT 的验证选择结果：rank16、learning rate 1e-4；原 SFT run SHA 是 `456bff10db51671d3604dfc54dedbe19c700b8cd2cb5c0fc8dfc608adf031c9d`，adapter safetensors SHA 是 `defbec5139f06a9a8b3f5daa92753e40a89db5f63a311d6c1341c5f46b4201ad`。

对固定输入顺序的前 65 个 train、26 个 validation 任务分别采样 4 条完整轨迹，temperature 0.8。所有 **91 组、364 条 rollout** 都执行并保留；没有看到足够 pair 就提前停止，也没有为同分组人为添加负例。

| split | 任务组 | 实际 rollout | 成功 / 全部 rollout | 同质组 | 最终编码 pair |
| --- | --- | --- | --- | --- | --- |
| train | 65 | 260 | 240 / 260 | 51 / 65 | 22 |
| validation | 26 | 104 | 99 / 104 | 22 / 26 | 6 |

train 的 51 个同质组包含 50 个全成功组和 1 个全失败组；validation 的 22 个同质组均全成功。其余组有成功也有失败，仍必须通过相同公开上下文与首个动作分歧检查。相同 chosen/rejected 对只保留一次。最终 28 个合格 pair 均通过原始 tokenizer 编码，训练和验证不混用。

这里的 240/260 等数值是 **SFT、temperature 0.8、该固定偏好任务子集** 的采样结果，不是最终 200 条 test 的 Pass@1，也不是四样本 `pass@4`。最终比较另行运行全部固定 test。

## 从一组真实输出理解偏好

`rollouts/group-0007/group_result.json` 保存 task `Td74dd9b592` 的 3 成功、1 失败结果。第 2 号 assistant event（从 0 开始）前的可见消息和真实工具 observations 相同，第一处分歧是：

```json
{"kind":"tool","tool":"apply_cancel","arguments":{"cancellation_quote_id":"CQUOTE-0001","idempotency_key":"REQd74dd9b592","order_id":"Od74dd9b592"}}
```

失败轨迹给出的同一工具动作是：

```json
{"kind":"tool","tool":"apply_cancel","arguments":{"cancellation_quote_id":"CQUOTE-0001","idempotency_key":"REQd74dd9b55","order_id":"Od74dd9b592"}}
```

两条都是合法 JSON、工具参数也有正确字段和类型，但失败动作改写了本轮公开的幂等键。**结构正确与参数有来源是不同判定。** pair 保留模型原始字符串，不把失败回复修正成另一条便于训练的文本。具体 chosen/rejected 原始 rollout SHA、相同 prefix 和编码 SHA 都在该组文件及最终 `pairs.jsonl.gz` 中。

使用 episode 最终成功/失败给首个分歧动作打偏好标签，是启发式归因：如果后面还发生其他错误，不能仅凭这对样本证明第一处动作差异的因果效果。因此代码要求共同 prefix，但文档不把这个约束夸大为因果识别。DPO 监督的是该单回合 assistant 动作；工具回包不作为模型 completion 训练。

## 面试追问

**为什么全成功也没有 pair？** 本项目的规则标签只有任务成功与失败，未定义成功之间的质量排序。全成功或全失败都无法可靠推出偏好方向，保留原组即可。

**为什么用 SFT 采样？** 使离线偏好更接近后续 DPO 起点的输出分布。它不保证更新后的策略仍在这个分布内，也不能消除离线偏好误标。

**为什么两个 beta 不能直接按 DPO loss 比？** beta 改变了 sigmoid 内相对 log-probability margin 的缩放。同一 beta 内可以按共同偏好验证 loss 选 checkpoint；跨 beta 的正式规则使用全部固定 100 条 validation 任务的严格成功数，平分选 0.1。

**小数据能说明什么？** 它证明了真实采样、公共上下文对齐、执行标签与可训练偏好编码的链路可以复现。22 个训练 pair 不支持大规模泛化或统计显著性结论；是否提升最终完整任务成功率必须看后续统一评测。
