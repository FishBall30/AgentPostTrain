# 实验索引

本页同时保留历史阶段与本机7B补全实验。旧 Day 5 的五组 0/12 是当时真实推理结果，不能覆盖或替代后来新合同的训练和评价。

## 7B 补全实验：已完成阶段

截至2026-12-12 16:28（UTC+8），四臂 SFT、完整 N=4 偏好采样和 beta=0.1 的第一条完整 DPO 臂已实际完成；其余 DPO、GRPO、四模型评价和部署仍在继续，不能把阶段完成写成总任务完成。

- [冻结合同与分母](../completion_contract.md) · [实现原理和面试追问](../completion_walkthrough.md)。
- [真实清洗 v2](../../reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution/run.json)：1640 primary候选/1624独立源任务，642个L2候选全部真实BGE/Judge；最终24train/16validation行。原6行负结果和一次有界方法修正见[记录](completion-clean-method-v2.md)。
- [四臂 SFT 结果](completion-sft-results.md)：每臂2epoch/6次实际更新，按共同validation CE选rank16/lr1e-4；低CE不替代任务成功率。
- [真实偏好结果](completion-preference-results.md)：91任务×4=364终态轨迹，1666实际模型输出；22/6偏好对来自14/4任务，不补造同质组输家。
- [beta0.1 完整 DPO](../../reports/runs/completion-dpo-beta01-v2/run.json)：source A `1088b77f707774f64613d09dbb87ef1fa7c95768`，产物 B `8f5107a60b78c6f2a24e03d3011bf3b9ab132d35`；44微批/12更新，reference前后相同，实际导出与best checkpoint12逐tensor一致。此处的偏好验证loss不是完整100validation任务成功率。
- [资源负尝试与修订](completion-memory-layout.md)：原失败/部分训练、BF16准备、unused-cache策略和实测慢窗口均保留，不宣称共享显存已彻底消失或唯一原因已证明。
- [本轮日报](../daily/2026-12-12-completion.md)记录完成与继续运行的边界。

## Day 5 真实 GPU 推理与失败基线

- [正式实验](20261210T225753216064+0800-day5.md)：代码 A `466b946ade1f26bbd496d60df194062f68ebd56b`，新 GitHub 克隆、新环境及重新验哈希的缓存资产；245 项测试、7 个预期步骤通过，5×12 次尝试全部失败，116 次真实调用。BGE 单工具检索 12/12；13 项审计通过，不宣称训练或推理收益。
- [首轮 train 开发](../../reports/runs/20261210T224559225117+0800-day5/run.json)与[一次阶段提示修正后的 train 开发](../../reports/runs/20261210T225035166022+0800-day5/run.json)：均 dirty 源码快照、245 项测试、各组 0/3。正式 test 前冻结，不隐去负面结果。
- [当日日报](../daily/2026-12-10-day5.md)索引检查、环境、下载失败/恢复及 BGE-only 文案更正。特别是单流下载的[原 running 记录](../../reports/runs/day5-model-download/20261210T131108829373Z/run.json)须结合[中断旁注](../../reports/runs/day5-model-download/20261210T131108829373Z/interruption.json)阅读。

## Day 4 实际 tokenizer 与训练输入准备

- [正式实验与复现](20261207T122854613770+0800-day4.md)：代码 A `61e58b3af15acb8eeecd4ae9d8dca7b08bb890c7`；直接在全新 GitHub 克隆、新环境和重新获取的真实 tokenizer 上执行。146 项测试通过，68 个 train assistant 回合、3,927 个目标 token；11 个产物与开发运行逐字节一致。train 偏好对为 0，4 个 test 差异保留隔离；没有模型训练。
- [开发记录](../../reports/runs/20261207T122709676080+0800-day4/run.json)：dirty 源码快照与完整原始输出，明确作为开发对照。

每次正式实验从 [实验模板](../templates/experiment.md) 和 [机器可读模板](../templates/run.json) 开始，分别保存到本目录与 `reports/runs/<run_id>/`。原始输出、分母、失败记录都应保留。

流程：先提交代码/配置获得 A → 确认工作区状态并运行 → 将引用 A 的记录提交为 B → push → 核对远端与结果链接。

Day 1 骨架检查如果有运行记录，仅证明文件与模板检查，不证明模型或业务功能有效。

## 实际骨架检查记录

- [20261206T105659355660+0800-scaffold](20261206T105659355660+0800-scaffold.md)：passed；仅文件/模板/链接/忽略规则。

## 实际沙箱验证记录

- [20261206T111656111889+0800-day2](20261206T111656111889+0800-day2.md)：completed；代码提交 `eef1fcc8a1e459302af0dc254e4bac0c1af621e6`，运行开始时工作区干净，45 项测试、4 个脚本场景与骨架检查全部通过。开发期记录也在该文档中索引。

这些是程序契约验证，不是模型评测或训练结果。

## Day 3 离线开发记录

- [20261206T123238363061+0800-day3](../../reports/runs/20261206T123238363061+0800-day3/run.json)：dirty 开发运行，附源码快照；93 项测试、Day 2 回归及六个步骤通过，14 个产物独立重建一致。36 任务、220 候选的脚本与清洗结果见同目录 dataset/summary.json，不是模型成绩。

## Day 3 正式验证

- [20261206T123429164852+0800-day3](20261206T123429164852+0800-day3.md)：A `ec3250333565395d7c4a410ab786e709bcc01b1e`，干净运行93 tests通过，14产物独立重建及全新克隆一致；包括原始候选、清洗漏斗、reference/no_retry脚本对照与全部失败。
# 当前暂停状态

2026-12-12 16:42（UTC+8）按用户要求保存并暂停；整体任务尚未完成。已完成beta0.1训练，其100条验证持久化47条。后续阶段没有启动，准确恢复边界见[暂停交接](../PAUSED_COMPLETION.md)。
