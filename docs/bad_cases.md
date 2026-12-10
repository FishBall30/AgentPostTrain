# 失败案例

Day 2–4 的内容是历史工程/数据负对照。以下 Day 5 案例来自真实 GPU 模型输出，失败原文未修复后重计成功。

## Day 5 正式模型的三个失败

统一来源为 [20261210T225753216064+0800-day5](experiments/20261210T225753216064+0800-day5.md)，代码 A `466b946ade1f26bbd496d60df194062f68ebd56b`、固定 Qwen 原始 Instruct、原 Day 3 test 任务。完整复现使用该实验中的新克隆命令和新输出目录；GPU 输出不保证跨硬件逐字节相同。

**D5-MODEL-01：公开参数已经存在，模型仍输出空 arguments。** [react_full / TASK-04ddebf85d60bc5ade6c](../reports/runs/20261210T225753216064+0800-day5/inference/react_full/TASK-04ddebf85d60bc5ade6c.json)的原始响应：

```json
{"kind":"tool_call","step_id":"direct","tool":"get_order","arguments":{}}
```

请求的公开 slots 已有订单号，期望调用携带这个已知参数。实际被 `invalid_tool_arguments` 拒绝，真实工具执行 0 次。不能把未进入轨迹的参数错误从模型输出质量分析中丢掉；本次共有 23 次这类停止。

**D5-MODEL-02：多一个右花括号。** [plan_full / 同一任务](../reports/runs/20261210T225753216064+0800-day5/inference/plan_full/TASK-04ddebf85d60bc5ade6c.json)原文末尾是 `"arguments":{"order_id":"ORD-04ddebf85d60bc5ade6c-A"}}}`。严格 JSON 解析得到 Extra data，后端保存 `INVALID_JSON`，运行器停止为 `backend_error`，真实执行 0 次。33 次后端错误均属此类，未发生模型加载失败或输出截断；不能误说成 CUDA 崩溃。后续可在 train/validation 上独立比较结构约束或显式修复策略，必须保留原文和修复身份；本次没有悄悄去括号后算成功。

**D5-MODEL-03：复制订单号时丢失后缀。** [plan_full / TASK-c786c62196f5f4b6675c](../reports/runs/20261210T225753216064+0800-day5/inference/plan_full/TASK-c786c62196f5f4b6675c.json)输出 `"order_id":"ORD-c786c62196f5f4b6675c"`，公开值实际以 `-A` 结尾。类型正确仍没有来源依据，`ungrounded_arguments` 门禁阻止执行，真实工具执行 0 次。

这个被拒绝的候选已进入 trajectory，评测器重新回放它时产生 `NOT_FOUND`。因此 evaluation 的 `tool_error_counts` 不能直接当作原运行器调用计数。全部正式 episode 的真实 `runtime_trace.tool` 只有 8 次 get_order：4 次成功、4 次注入 TOOL_TIMEOUT，没有真实 NOT_FOUND、报价或写操作。

**本次记忆消融没有激活差异。** 所有 episode 的 retained_pairs 最多 1，dropped_pairs 和摘要注入均为 0；每个任务在 plan_full/window/summary 的模型请求完全相同。相同零分不能证明窗口或摘要无用，需先获得能运行足够长的合法模型轨迹，再独立评估该机制。相应工程单元测试覆盖长轨迹，不冒充真实模型已走通。

这些正式错误尚未通过模型训练修复。只做过一次 train 阶段提示修正，前后均各组 0/3；正式 test 后保持执行代码不变。

## Day 5 已复现的工程问题

- **无关成功记录解除 pending。** 审查中用真实沙箱复现：订单甲提交后响应丢失，再查询订单乙的旧成功变更，旧记忆逻辑错误清空甲的pending。现仅匹配原请求参数的成功提交，或订单号+报价号一致的变更确认才可解除。`test_real_unrelated_change_cannot_resolve_unknown_submission`使用真实状态和幂等回放覆盖。
- **未知提交后的二次传输失败。** 同一请求重试再次超时/不可用，不代表首次提交未发生。运行器必须继续锁定原payload，拒绝换键、伪成功与超预算重试；测试同时检查只发生一次变更。
- **大有限向量归一化溢出。** 输入`[1e308,1e308]`在平方求和实现中会得到无穷范数，结果错误变为零向量。改用稳定`math.hypot`并验证范数；该反例不声称真实BGE出现过这种幅值。
- **资产下载中的真实阻塞。** 原单流下载较慢，停止后保留原日志和partial；首次分块下载因官方`us.aws.cdn.hf.co`未纳入白名单而失败，补精确官方子域后重跑。后续发生真实TLS EOF，保留已完成块并只在重新校验后恢复；证书错误不会按EOF重试。它们不是模型失败，也不被从实验历史删除。

## Day 4 负对照与数据限制

[正式实验](experiments/20261207T122854613770+0800-day4.md)的代码 A 为 `61e58b3af15acb8eeecd4ae9d8dca7b08bb890c7`。使用固定真实 tokenizer，独立构造三个明确标记的负对照：用户内容注入 `<|im_start|>`、注入 special=false 的 `<|fim_prefix|>`、把最大长度设为 32。前两项均产生 `RESERVED_MARKER_IN_MESSAGE`，第三项为 `MAX_LENGTH_EXCEEDED`；全部没有训练样本输出。记录保留在同一正式 dataset 的 `tokenizer_controls.json`；不能将这些人工探针称为模型失败。

该发现说明仅检查 tokenizer 的 `all_special_tokens` 不足，须覆盖完整 added vocabulary。长度处理选择整回合拒绝，避免截断工具 JSON 后仍给予不完整目标监督；并不意味着当前小样本已经覆盖所有自然语言注入或超长场景。

另一个实际限制是偏好训练对为零：36 个任务中 32 平局、4 个差异全在 test/fault_recovery，不能移入训练。本次保留全部决策与隔离状态，没有新造 rejected 轨迹凑数。旧 no_retry 失败和此前实验没有被改写。

新增案例时记录：case_id、来源 run_id、代码 SHA、输入/数据版本、预期行为、实际输出、复现命令、已确认原因或待验证假设、修复与复验结果。保留原始失败证据，不用重跑成功覆盖第一次失败。

## Day 2 开发期发现：初始化数据的类型与可序列化边界

审查中构造 schema_version=true，旧实现会因 Python 的相等判断将其当成1；给订单添加 note=NaN，旧实现会保存额外字段，首次生成状态哈希时抛出非有限JSON错误。另有 sku=[] / status=[] 在成员查询时触发非预期TypeError。

这些问题在首次版本化代码提交前修复：版本号用严格整数类型判断；fixture各层只接受明确字段；先验证引用类型，再进行成员查询。回归测试覆盖版本类型、额外字段、NaN和无效引用。发现来源是开发期审查复现，不伪造为某个历史线上事故或已提交版本的失败。实际测试日志见实验索引。

## 可重复的业务失败场景

演示保留真实执行产生的INVALID_ARGUMENT、OUT_OF_STOCK及EXECUTION_UNKNOWN轨迹。最后一类发生时订单已经改变，原键重试返回首次change_id，不再次扣库。演示的补参和重试由脚本完成，不属于LLM行为。

补充边界：开发检查还构造了极大的初始订单版本号（10**5000），会在JSON整数编码时触发异常。现将初始版本限制在1到1000000000，并纳入同一fixture数值边界回归测试。它是模拟器输入范围，不代表真实业务版本号的统一限制。

## Day 3 提交前审查发现

以下是开发期审查/单例内存探针发现，均在首次 Day 3 代码提交前修正；不伪造为线上故障或历史模型实验。

- Python 的字典相等会把 `True` 和 `1` 当成相等，可能使伪造 observation 或用户补充数量绕过比较。现用严格 JSON 规范化哈希比较，回归测试覆盖类型保真。
- `Counter(mapping)` 会采用 mapping 的值作为计数，而不是给每个任务 ID 计 1。完整评价集合检查改用 `Counter(mapping.keys())`，正常一任务一候选才能通过。
- Python 内存候选中混入非字符串字典键时，排序哈希曾抛 TypeError；L1 现递归检查严格 JSON 类型、有限数值与深度，以拒绝结果表示错误。
- 若轨迹因 NaN 等全局错误提前返回，仅根据“未出现逐调用错误”会误把未知工具计为 schema 合法。现逐调用独立核验工具白名单与参数，L1 未回放的参数来源统计单列未评分调用。

预声明的负对照、实际运行失败及策略消融结果以 Day 3 实验索引为准。`no_retry` 保留预期故障后的失败，不改成成功样本；结构化事实校验也不代表已理解所有自然语言回答。

## Day 3 实测策略失败

[正式实验](experiments/20261206T123429164852+0800-day3.md)记录 reference=36/36、no_retry=32/36。四个故障任务在no_retry均失败；其中`TASK-04ddebf85d60bc5ade6c`提交后响应丢失，业务状态达成但未核实回答，整体判失败。完整错误、状态与轨迹保留；没有将有效实验中的失败视为CLI崩溃，也未从分母删除。
