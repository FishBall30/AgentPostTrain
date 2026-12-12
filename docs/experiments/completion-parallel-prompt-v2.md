# Parallel 公开输出类型澄清：保留真实失败

首次只运行 train 固定八条，16 次真实模型输出和 24 次实际只读调用均保留在 `reports/runs/completion-parallel-train-v1`。八个任务都通过三个读取的前置校验并使用三个独立 worker，八组都实际观察到短调用重叠；但模型把最终 facts 写成值数组，全部严格失败 `FINAL_FIELDS`，成功数为 **0/8**。执行层成功不能代替输出合同成功，也不构成并行加速证据。

原 prompt 已列出十个字段名，但没有显式说明 facts 必须是对象。唯一一次 train 侧开发修改只追加：“facts必须是JSON object（对象），key恰好为上述十个字段名，value逐一来自实际observations；禁止把facts写成array（数组）。”没有提供私有目标或参考值，评分器仍要求十个字段的同名、同类型、同值匹配；没有把已生成数组转成字典。

新 producer 使用 `parallel-read-episode-v2`。独立 replayer 精确重建 v1/v2 两种公开请求，不能只修改版本号而沿用另一版本请求。primary cleaner 只接受 v2，v1 中任何成功或失败都不能被混选进主候选集。v2 固定同八条 train 和八条 validation，保留所有结果；即使再次失败也不继续调整 prompt。该修改依据仅是 train 的八条，尚未运行过 parallel validation/test。

主候选仍为 **1640 条 / 1624 个独立源任务**。加上这八条完整开发记录，计划完成候选记录账本为 1648；该数不是所有基础设施尝试、模型原始输出或独立任务数。teacher 原故障与中断还存在未闭合的 raw 输出，必须另外报告，不能从候选记录数推导请求总数。清洗后的 encoded 行数又是另一分母。

v2 实际模型结果应以随后新目录的原始 run 为准；这里记录的是修改原因和固定边界，不能从源码与 CPU 控制通过推断新模型成功。
