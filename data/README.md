# 数据契约与隔离

**Day 5 继续复用固定 Day 3 任务，并新增真实模型推理入口。** 历史 Day 4 已实现真实 tokenizer 的 SFT 输入准备；SFT/DPO、API 合成与 LLM Judge 仍未运行。Day 5 使用原始指令模型输出，BGE仅用于工具发现，不将其称为 Day 3 轨迹语义去重。运行结果以[实验记录](../docs/experiments/README.md)为准。

Day 5 正式消融每组使用相同12个test任务（3个语义族各4变体），五组共60次尝试，不能称60个独立任务或200条独立评测。开发仅从train选择，真实后续用户回复仍由harness在相应clarify之后提供。检索目录54文档和12查询是原创合成压力夹具；6个可执行工具，48个不可执行的发现文档。模型权重/依赖与生成记录通过固定清单和源码关联。

[shop_state.json](samples/shop_state.json) 和[版本清单](manifests/shop_state.v1.json)保留为 Day 2 开发夹具。Day 3 每个任务由生成器构造独立 fixture，不把这个已用于开发的固定样例当作独立泛化测试集。

## 数据范围

当前任务域为本地模拟订单查询与换货，不接入真实订单或支付数据。每个 fixture 有两个订单和两个 SKU，除目标订单外保留一个不得修改的旁单；金额单位为分，源数量为 1–3，库存由任务构造。每个实体 ID 由 seed、family 和 variant 确定。来源标记为 `original_synthetic_scripted / day3-v1`，不是 LLM 生成或真实客户数据。

默认 `seed=20261206`、每族 4 个变体，共 36 个任务，三个 split 和三种难度各 12 个。生成器允许每族 1–100 个变体；增加变体数不增加独立语义族。不能以原计划的 1,500–2,000 条 LLM 训练轨迹或 200 条模型测试替代当前清单。

## 已实现的任务记录

任务顶层严格为 `schema_version=1`、`task_id`、`group_id`、`template_id`、`scenario_family`、`difficulty`、`split`、`provenance`、`visible`、`private`；校验器拒绝缺字段、未知字段和错误类型。

| 字段组 | 当前实际内容 |
| --- | --- |
| 身份与来源 | `task_id`、`scenario_family`、`template_id`；`provenance.kind/version` |
| 隔离标识 | `split` 与 `group_id`；group 即原始任务族关联，不另造 `original_id` |
| 公开输入 `visible` | `instruction`、`intent`、`slots`、`idempotency_key`；slots 只允许 order_id/target_sku/quantity，可缺失 |
| 初始环境 | `private.fixture`，沿用 Sandbox 的五字段合成状态契约 |
| 预期条件 | `private.goal`：kind、order_id、target_sku、quantity、error_code、missing_slots |
| 异常与交互 | `private.faults` 的 tool/kind/times；`user_replies` 的 requested_slots/text/slots |
| 运行预算 | `max_calls=16`、`max_events=40`、`max_retries=1`，固定在 private 中 |

`public_view(task)` 只深拷贝 visible 四项并附带真实 `tools` Schema，不暴露 task ID、family、split、goal 或故障。外层 harness 负责初始化 fixture、注入故障和按被询问槽位发送固定回复；策略只接公开视图与工具/澄清回调。`private` 表示策略不可见，并不是这里含有真实个人隐私。不同候选均从自己的初始状态重建沙箱。

## 已实现的轨迹记录

轨迹顶层为 `schema_version=1`、`trajectory_id`、`task_id`、`producer`、`events` 和 `final_state_sha256`。运行级时间、环境和代码版本在外层运行记录中保存；当前不包含模型原始输出或模型推理耗时。

事件有 assistant `tool_call`、完整 tool response、assistant `clarify`、固定 user reply 和 assistant `final`。final 必须唯一且位于最后，包含 `outcome/text/facts`。lookup facts 来自真实订单返回；change facts 精确包含 order_id、target_sku、quantity、change_id、payable_cents、refund_cents、order_version。缺参无回复时仍先生成 clarify 事件，再终结为等待澄清。

`scripted_reference` 在限定故障下原参数重试一次；`scripted_no_retry` 不重试。提交后响应丢失须保持原幂等键。对 INTERNAL_ERROR 的安全重试仅基于本模拟器提交前回滚的明确实现，不能推定任意远程服务都可如此重试。

参数来源应能追溯至用户输入、合法默认规则或先前工具结果。业务工具若允许默认值，需要在契约中预先说明；缺失必需参数不能由评测器替模型补齐。模拟器的成功判据应基于状态与约束，而非模型最后一句“已完成”。

## 当前分组与后续训练隔离

| split | 难度 1 | 难度 2 | 难度 3 |
| --- | --- | --- | --- |
| train | lookup | missing_order | change_success |
| validation | unsupported | missing_target | business_reject |
| test | clarify_only | missing_quantity | fault_recovery |

每个 family 的所有变体归同一 template/group/split，校验器拒绝重复 task ID 和跨集关联；另查相同 visible+fixture 是否跨集。change_success 包含正价差和退款；business_reject 交替已发货/缺货；fault_recovery 的四个默认变体依次注入 get_order timeout_before、get_order unavailable、apply_change internal_error、apply_change timeout_after_commit。

这些集合是小规模离线协议检查，不是九类场景以外的统计泛化证明。train/validation/test 的用途在未来接入模型时继续遵守：

1. **先确定场景族和划分规则，再扩充样本。** 同一原始任务、实体组合的轻微改写、同模板演化轨迹归入同一组，避免仅随机按行切分。
2. **训练集**用于 SFT、偏好样本构造与训练；**验证集**用于提示词、超参、去重阈值和奖励规则选择；**测试集**仅用于冻结方案后的评价。
3. 当前 L3 只做同任务精确去重，未做跨集语义近似检索。接入语义模型后再检查集合内外近似，BGE 相似度 0.92 仍只是待验证候选阈值，不自动成为质量保证。
4. 数据生成提示、少样本示例、工具检索索引和人工审核流程均须检查是否引入测试答案。生成过程不能读取测试轨迹来补训练集。
5. 若查看测试失败后据此改模型、规则或数据，记录该事实；继续使用该集合时明确其已参与开发，必要时建立新的独立测试版本。
6. 保存 split 清单、文件散列、任务 ID 和版本。任何增删、重新划分或规则变化都生成新版本，旧结果保留原口径。

数据量不足时可以先称“小规模开发检查集”。没有独立评测条件时，不将其称为泛化性能验证。

## Day 4 SFT 数据契约

冻结的 [Day 3 输入清单](manifests/day4_inputs.json)包含三份 accepted 文件、任务、两种完整策略轨迹、split 和来源运行。所有字节必须匹配清单与原运行记录；accepted events 再次真实回放后才转换为公开消息。工具 observation 来自当前回放，用户补充仅在对应事件发生后出现；private goal、未来回复和评价标签不进入 prompt。

`conversations.train/validation/test.jsonl` 分别保存角色消息和追溯元数据；只有 train 生成 `train.examples.jsonl`。每个 assistant 回合独立成例，使用[固定 tokenizer 清单](manifests/qwen_tokenizer.json)的官方工具模板完整渲染、单次分词，并核对官方模板直接输出的 IDs。labels 仅含当前 assistant 正文与 EOS；prompt、历史 assistant、tool 和模板尾换行均为 -100。右侧 padding 的 attention 为 0、label 为 -100；真实上下文 attention 为 1。

超长整回合拒绝，不截半工具 JSON；reserved/added-token 字面量注入会被拒绝。每个接受/拒绝写入 `encoding.decisions.jsonl`，三个明确标注的人造 tokenizer 负对照单独保存。`review_samples.json` 是待人工审核样本，并不表示已获人工确认。详见 [Day 4 教程](../docs/day4_walkthrough.md)。

- 明确 system、user、assistant、tool 等角色及工具调用序列，使用所选模型实际支持的聊天模板。
- 工具结果由模拟器真实产生，不把模型臆造的 observation 当作执行证据。
- 在训练前人工检查少量渲染后的 token 与 labels，确认哪些 Assistant 输出参与 loss，User/Tool 内容是否按方案屏蔽。
- 混入通用语料前确认来源与许可，记录实际比例和抽样种子；15%–20% 是候选设计范围，不是防遗忘的保证。
- 记录截断、超长、多工具调用、空回复与格式失败的处置，不能丢弃不利样本后不报告。

## 未来 DPO 偏好对契约

Day 4 已实现 `preference.decisions.jsonl` 资格审核：两种脚本策略必须共享任务、公开输入和 fixture，并通过可信执行记录检查。当前 train 没有成功/失败严格差异，四组差异全在 test/fault_recovery；不得搬入训练，也不补造失败。因此今天没有 DPO 训练对或 DPO 训练结果。

一对 chosen/rejected 应共享同一提示、可见上下文、可用工具和初始环境。保存采样模型 revision、解码参数、采样次数、原始候选、执行结果及偏好理由。

优先比较可验证的成功/失败或合法性差异。若两条都成功而仅比较成本，需要先定义成本口径及不牺牲必要步骤的约束。没有可区分偏好的候选不强行编造正负标签；失败轨迹也不能事后改写成看似真实执行的记录。

SFT 模型生成一次偏好集后离线训练，应明确写作“由当前模型采样构造的静态偏好数据”。只有真实实现重复采样和更新循环，才描述对应在线迭代流程。

## 清洗与质量审核

当前三层离线实现为：

1. **L1**：轨迹/事件结构、工具名与参数 Schema。
2. **L2**：从初始状态真实回放，核对完整工具返回、参数来源、澄清协议、最终状态哈希、业务不变量和结构化 final facts。预期错误后正确恢复不因“出现过错误”而自动淘汰。
3. **L3**：对已通过前两层的候选，以 task_id、events、final_state_sha256 的规范 JSON 哈希做同任务精确去重，排除 trajectory_id/producer 元数据；events 中的文本和字段值仍参与哈希。不做 BGE 相似度或 LLM Judge。

原始候选由 reference 轨迹及预先声明的负对照组成，负对照标签来自构造方式而不是清洗器输出。包括精确重复、错误 final facts、错误状态哈希、未知工具、虚构 observation、猜造 quote_id；它们不声称来自真实模型。未通过候选仍保存原因，不覆写成成功。

每层记录实际输入/通过/拒绝数、原因及样例；本文不预填结果。自然语言 text 未被语义评判，结构化 facts 才有事实校验。所谓“清洗精度”仍需独立抽查、人工标签和明确分母，规则通过率不能替代。四项脚本对照指标与分母见[项目说明](../README.md)，不称 LLM Pass@1 或完整幻觉率。

## 发布与证据保留

公开仓库适合保存获准发布的小样例、数据卡、生成与清洗代码、split manifest、配置和去敏后的结果。完整数据、模型文件、缓存、密钥、包含敏感信息的原始日志应按来源条件单独管理，不通过更改扩展名绕过忽略规则。

正式 manifest 应能定位数据来源与固定版本，记录文件散列、实际记录数、划分方式、生成/处理命令和代码 SHA。模型 revision、API 服务版本可用性、外部服务变化和随机性可能限制逐位复现，应注明实际可复现范围。

每次数据实验使用 [实验模板](../docs/templates/experiment.md) 和 [运行模板](../docs/templates/run.json) 建立新的记录。不得先填写成功率，再按目标筛选数据；真实失败、超时与未执行必须保留各自状态。
