# 已实现测试

Day 5 新增真实沙箱驱动的运行时测试、HTTP适配器边界、HTTP→runtime→sandbox→replay 集成、摘要恢复关联、检索排名与可执行边界、资产完整性、分块下载与恢复，以及六个算法的独立枚举校验。HTTP服务和向量fixture均有明确身份，**不代表Qwen/BGE或vLLM的模型实验**；真实模型结果由`run_day5.py`另行保存。

未知提交恢复覆盖：原始提交丢响应后，相同请求再次遇到失败仍保留原幂等载荷；不能换键或用无关变更解除pending。类型、格式、依赖循环、预算、无来源参数、错误JSON与超时均验证失败路径。

```powershell
python -m unittest discover -s tests -p 'test_*.py' -v
```

使用标准库 unittest；测试自行加入 src 路径，无需安装包。

Day 4 新增三组有针对性的检查：`test_sft_messages.py` 检查事件时序、真实 observation、隐藏状态隔离、跨 split 污染及偏好可信性；`test_sft_encoding.py` 用独立可控 tokenizer 和手算例验证 BPE 边界、EOS/换行、mask、超长/注入拒绝、padding 和 causal shift；`test_day4_cli.py` 检查固定输入、篡改/路径/类型、配置与 CLI 的失败保留。可控 tokenizer 的测试不替代实际 Qwen 验证；`record_day4.py` 在完整测试之后实际运行固定版 Qwen 的数据准备和三个负对照。

Day 4 正式运行使用 `.venv/Scripts/python.exe scripts/record_day4.py`，并在全新 GitHub 克隆、全新环境和重新获取的 tokenizer 上复现。正式测试总数、训练回合数及独立审计以最新[实验索引](../docs/experiments/README.md)为准。全部处理属于数据准备，不调用模型 forward，不产生模型训练 loss。

- `test_sandbox.py`：严格 Schema、fixture 字段与数值、六工具业务路径、独立手算费用/库存、同 SKU 换数量、缺货/旧报价/跨订单报价、深拷贝、调用预算、故障原子性、提交后响应丢失、幂等冲突及同实例并发。
- `test_demo.py`：通过真实子进程验证默认演示、任意工作目录、拒绝覆盖输出、缺失/损坏输入，以及合法但不满足演示预期时的非零退出。
- `test_day3_cli.py`：真实进程验证任意工作目录、独立重建、拒绝覆盖、非法配置、保留 no_retry 失败的有效评价，以及 JSONL 重复键拒绝。

Day 3 的检查围绕任务合同、分组隔离、公开视图深拷贝、策略不可见目标、真实回放及候选评价展开。关键验收包括：相同配置可重建；同族/同模板/同组不跨 split；补参只能来自匹配回复；未知工具、虚构 observation、猜造报价、错误 facts 或状态哈希被识别；受控重试保持原幂等键；同任务精确重复被去除；每任务一次评价拒绝漏项和重复候选。具体已编码断言以 `test_day3.py` 的当前内容为准。

reference/no_retry 是脚本策略对照；人为构造的负对照用于检查验证器，不是自然发生的 LLM 失败。没有使用 BGE/Judge 或模型生成来替代判据，规则通过不证明自然语言 text 语义正确。阅读方法及指标范围见 [Day 3 教程](../docs/day3_walkthrough.md)。

新增检查的通过情况、测试数量、退出码与原始输出以实际 [运行记录](../docs/experiments/README.md) 为准，不在执行前填写成绩。测试不是模型成功率，也不覆盖持久化、多进程、真实网络延迟或安全代码隔离。Day 2 的历史记录继续保留；新增 Day 3 文件后应由新的运行记录证明当前版本。

已观察的首轮 Day 3 开发运行共 93 项测试通过（原 45 项 + Day 3 数据层 42 项 + Day 3 CLI 6 项）；工作区非干净并保存源码快照，详见实验索引。正式结果须引用对应代码提交，不用开发快照冒充旧 HEAD。

[正式干净运行与全新克隆](../docs/experiments/20261206T123429164852+0800-day3.md)现已确认93项测试通过；正式运行引用完整源码A，开发记录保留。
