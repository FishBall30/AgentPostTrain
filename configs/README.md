# 配置约定

Day 2 的业务输入位于 `data/samples/shop_state.json`；工具参数 Schema 和服务费常量随源码版本管理。`Sandbox(..., max_calls=32)` 是会话预算入口，演示显式使用 32；`record_run.py --timeout` 是检查进程的运行上限。

Day 3 的离线入口 `scripts/run_day3.py` 显式读取 `--output`、`--seed`（默认 20261206）和 `--variants-per-family`（默认 4）。`tasks.py` 冻结九个 family 的 split/难度映射，任务契约版本为 `day3-v1`；每任务预算固定为 16 次工具调用、40 个事件、最多一次策略重试。`no_retry` 对照禁用重试，其他任务与环境相同。

任务/轨迹的 `schema_version=1`，哈希使用 UTF-8、sort_keys、紧凑分隔符、ensure_ascii=False、allow_nan=False 的规范 JSON。数据与配置版本变化后另存新产物，不能把旧日志当成新配置的结果。

当前没有隐式加载本目录配置文件，也没有 API、模型、BGE、Judge 或训练配置。模型实验已明确延期；接入时再固定模型 revision、聊天模板、推理解码、环境与指标口径。密钥不进入配置或日志。实际任务契约见 [data/README.md](../data/README.md)，复现入口见 [scripts/README.md](../scripts/README.md)。
