# 配置约定

## Day 5 推理与消融

[day5.json](day5.json)固定原始 Qwen 指令模型身份、CUDA BF16、greedy、seed=20261210、总上下文8192（含最多512新token）、每任务最多12个执行回合、8个计划步骤、相同工具载荷最多2次、BGE Top-6及五个实验组。运行前固定配置，观察 test 结果后不能悄悄调参覆盖原运行。

正式默认完整 test split；开发可 `--split train --limit 3`，选择每语义族首个任务后按源顺序补足，实际任务 ID 与 effective_selection 单独记录，不能冒称完整12任务评测。所有变更使用新输出目录。

Day 2 的业务输入位于 `data/samples/shop_state.json`；工具参数 Schema 和服务费常量随源码版本管理。`Sandbox(..., max_calls=32)` 是会话预算入口，演示显式使用 32；`record_run.py --timeout` 是检查进程的运行上限。

Day 3 的离线入口 `scripts/run_day3.py` 显式读取 `--output`、`--seed`（默认 20261206）和 `--variants-per-family`（默认 4）。`tasks.py` 冻结九个 family 的 split/难度映射，任务契约版本为 `day3-v1`；每任务预算固定为 16 次工具调用、40 个事件、最多一次策略重试。`no_retry` 对照禁用重试，其他任务与环境相同。

任务/轨迹的 `schema_version=1`，哈希使用 UTF-8、sort_keys、紧凑分隔符、ensure_ascii=False、allow_nan=False 的规范 JSON。数据与配置版本变化后另存新产物，不能把旧日志当成新配置的结果。

Day 3 没有隐式加载本目录配置文件，也没有 API、BGE、Judge 或训练配置。模型实验已明确延期；接入时再固定模型 revision、推理解码、环境与指标口径。密钥不进入配置或日志。实际任务契约见 [data/README.md](../data/README.md)，复现入口见 [scripts/README.md](../scripts/README.md)。

## Day 4 离线训练准备

[day4.json](day4.json)由 `run_day4.py` 显式加载：仅 `train` 导出训练回合，默认最大 4096 tokens、右侧 pad 到 8 的倍数，不 packing，不训练模型；超长整回合拒绝，不能截半工具 JSON。配置拒绝未知字段、bool 冒充整数、改为 test 训练及不整除 padding 的长度。

[输入清单](../data/manifests/day4_inputs.json)固定 Day 3 真实运行中的 8 个文件及其字节哈希，包含已接受三 split、实际 reference/no_retry 轨迹、分组与来源运行。模型输入仅由公开需求和此前已发生事件形成；这些 provenance 文件用于验证，不作为 prompt。tokenizer 八文件固定于[独立清单](../data/manifests/qwen_tokenizer.json)。
