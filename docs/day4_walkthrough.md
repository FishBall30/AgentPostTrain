# Day 4：把可信工具轨迹转换为可审查的 SFT 输入

实际开发日期：2026-12-07。本轮承接用户此前“先离线可复现，模型实验配置后再运行”的选择，完成消息构造、真实 tokenizer 编码、loss mask、batch 整理与偏好可用性审计。**没有下载模型权重，没有模型 forward、SFT、LoRA、DPO 或模型效果对比。** 原十天计划中 Day 4 的训练与消融仍是未来工作，不能把仓库阶段编号当作这些实验已经完成。

[正式运行](../reports/runs/20261207T122854613770+0800-day4/run.json)已经完成：代码 A `61e58b3af15acb8eeecd4ae9d8dca7b08bb890c7`，146 项测试通过，68 个 train assistant 回合样本，11 个产物与开发运行逐字节一致；[全新克隆复验](../reports/runs/day4-clean-clone/run.json)包括新环境和新下载 tokenizer。**人工训练样本审核仍为 pending。** 历史数据来源见 [Day 3 正式实验](experiments/20261206T123429164852+0800-day3.md)。

| 本轮实际结果 | 数值与解释 |
| --- | --- |
| 对话 | train / validation / test 各 12；只编码 12 个 train 对话 |
| assistant 回合样本 | 68：52 个 tool_call、4 个 clarify、12 个 final；不是 68 个独立任务 |
| 监督 token | 3,927，包含当前 assistant 内容与结束标记 |
| 输入 token | 111,227，包含每回合样本重复携带的历史；不是去重后的语料量 |
| 单例长度 | 1,100–2,475 token；本批编码拒绝 0，不代表拒绝门禁可以省略 |
| 偏好 | train 可用 0；test 四个差异仅保留审计 |
| 历史回归 | Day 2 演示通过；Day 3 的 13 个非汇总产物逐字节一致，summary 行为一致 |

统计来源为[正式 summary](../reports/runs/20261207T122854613770+0800-day4/dataset/summary.json)及其同目录 `train.examples.jsonl`；这些是数据准备结果，不是训练 loss 或模型效果。

## 1. 先理解今天的数据路径

```text
固定 Day 3 输入及其哈希
  → 验证任务关联、split 和实际工具回放
  → system / user / assistant / tool 消息
  → 官方 Qwen 聊天模板 + 真实 fast tokenizer
  → 每个 train assistant 回合一个样本
  → input_ids / attention_mask / labels
  → 超长拒绝记录、padding 探针、人工审阅样本
```

[输入清单](../data/manifests/day4_inputs.json)绑定 Day 3 的任务、三个 accepted 文件、reference/no_retry 轨迹、split 清单和原始 `run.json`。管线检查文件大小、SHA256、原运行状态与源码身份，不读取某个目录里任意“最新结果”。输入使用原创合成任务；`private` 表示策略不可见的评测器信息，不是现实个人隐私。

默认 36 个任务、每 split 12 个，是 Day 3 已核验的输入事实。family/template/group 整体隔离仍然成立，不能声称拥有 200 个独立模型测试或统计充分的泛化结果。Day 4 不重新随机切分，也不为了增加训练样本把 held-out 任务挪到 train。

## 2. 什么内容可以进入模型上下文

阅读 [sft_messages.py](../src/agentposttrain/sft_messages.py) 的 `build_conversations`。每个候选都必须与任务唯一对应，真实 replay 的 L1 和 L2 均通过，且 producer 不能是 `negative_control`。重复 ID、错误关联、跨集合泄漏或伪造 observation 会使输入被拒绝，不能“修好文本”后继续冒充原轨迹。

工具定义从沙箱的 `public_view` 获取，独立作为 `tools` 传给聊天模板；业务执行、回放与展示使用同源 Schema。初始 user 消息只规范序列化四项可见信息：`instruction`、`intent`、`slots`、`idempotency_key`。固定 system 消息说明工具调用以及 JSON clarification/final 协议。

| 实际事件 | 消息转换 |
| --- | --- |
| assistant 工具调用 | `role=assistant`、空 `content`、一个带真实名称和参数的 `tool_calls` |
| tool 返回 | `role=tool`、工具名、独立回放得到的完整 response 规范 JSON |
| assistant 追问 | assistant 内容为实际 `kind/ requested_slots/ text` JSON |
| 用户补参 | 事件发生后才追加 user 内容，包含该次实际 `text/slots` |
| assistant 结束 | assistant 内容为实际 `kind/outcome/text/facts` JSON |

规范 JSON 使用排序键、固定分隔符、UTF-8 字符保留与禁止 NaN。任务 ID、split、group、family、输入/夹具/轨迹哈希是 record 元数据，不混入消息。原始 goal、注入 fault 与尚未发生的用户回复不会进入上下文。

例如缺少订单号的轨迹：初始 user 缺 `order_id` → assistant 追问 → user 补号 → assistant 调用 `get_order`。预测追问的样本只能看到前两条消息；预测工具调用的样本才允许看到补号。不能预先把完整对话或私有标准答案拼到每个 prompt 后面。

## 3. 为什么锁定真实 tokenizer，却仍不算训练模型

本轮固定 `Qwen/Qwen2.5-1.5B-Instruct` 的 tokenizer/profile revision：

```text
989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

[资产清单](../data/manifests/qwen_tokenizer.json)只允许八个文件：`LICENSE`、`README.md`、`config.json`、`generation_config.json`、`merges.txt`、`tokenizer.json`、`tokenizer_config.json`、`vocab.json`，合计 11,504,784 字节，约 11.5 MB。资产来自官方固定 revision，以官方 Git blob SHA1 和固定 SHA256 校验。许可证来源是该 revision 的 [Apache-2.0 LICENSE](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/LICENSE)。

Windows x64 CPython 3.14 环境使用 [20 项固定依赖及 wheel 哈希](../requirements/day4.lock.txt)，其中 Transformers 4.57.6、Tokenizers 0.22.2、Jinja2 3.1.6。安装脚本拒绝 torch 等模型运行库；加载使用本地文件、关闭远程代码执行，并在前后复核资产。`config.json` 和 `safetensors` 库的存在不代表已下载权重或运行模型。本轮做的是实际模板渲染与分词验证。

## 4. 每个 assistant 回合怎样变成一个样本

阅读 [sft_encoding.py](../src/agentposttrain/sft_encoding.py)。编码器只为 `train` 生成训练例子；validation/test 保留对话便于审查，但不进入 `train.examples.jsonl`。

设某个目标 assistant 回合在消息列表中的位置为 `i`：

1. 对 `messages[:i]` 应用官方 `apply_chat_template`，启用 `add_generation_prompt=True`，得到历史和当前 assistant 头部。
2. 对 `messages[:i+1]` 应用同一模板，关闭 generation prompt，得到包含当前完整回答的文本。
3. 要求完整文本确实以 prompt 开头。对完整文本一次分词，取得 offset mapping；再与 `apply_chat_template(..., tokenize=True)` 的 token ID 逐项比较。
4. 根据字符边界定位当前 assistant 内容到 `<|im_end|>` 的监督区间；边界切进 token 时拒绝该回合，不猜测或移动标签。

不能分别 tokenize(prompt) 和 tokenize(answer) 再拼接：子词切分可能依赖拼接边界，字符长度也不是 token 数。实现同时检查 offset 覆盖和边界；中文 UTF-8 回退可能出现共享字符区间，不能机械要求每个 token 恰好覆盖互不相交的字符，但跨监督边界仍必须拒绝。

| token 区域 | `attention_mask` | `labels` |
| --- | --- | --- |
| system、user、工具定义、历史 assistant、历史 tool、当前 assistant 头部 | 1 | -100 |
| 当前 assistant 内容，包括工具调用模板正文、clarify 或 final JSON | 1 | 对应 `input_ids` |
| 当前 assistant 的 `<|im_end|>` | 1 | 对应 EOS token ID |
| 模板在结束标记后的换行 | 1 | -100 |
| batch 右侧 padding | 0 | -100 |

**loss mask 与 attention mask 不是一回事。** prompt 的 `labels=-100` 表示这些位置不作为本样本的预测目标；`attention_mask=1` 仍让后续目标读取它们。历史 assistant 在后续回合样本中被屏蔽，但在它自己的样本中受监督；工具 observation 是上下文，不让模型以 assistant 身份学习生成服务器返回。

本轮没有 packing。每个完整回合作为独立一行右侧 padding，样本之间不共享上下文；未来接入模型时仍需使用模型正确的 causal attention。默认 `max_length=4096`、padding 到 8 的倍数。超过长度的**整个 assistant 回合拒绝**并记录原因，不切断工具 JSON、遗漏 EOS 或留下貌似完整的尾段。

## 5. labels 为什么不能提前移动一位

令完整序列为 `x[0..T-1]`，标签 `y[t]` 与同位置输入 token 对齐：监督位置为 `x[t]`，其余为 -100。因果语言模型在位置 `t-1` 预测 token `t`，诊断损失为：

```text
L = - sum(log softmax(logits[t-1])[y[t]], t=1..T-1 且 y[t] != -100)
    / 有效目标 token 数
```

数据准备不预先 shift labels。未来训练器若已内部 shift，再手工移动会错位。当前 `masked_causal_cross_entropy` 是标准库的解析检查：两类均匀 logits 应得到 `ln(2)`；改变只用于被忽略标签的 logits 不改变损失。它检验索引和分母，不是 Qwen forward，也不是模型训练 loss。

## 6. 控制标记为何必须拒绝，不能静默清洗

真实 tokenizer 的 added vocabulary 有 22 项。部分保留标记的 `special=False`，仅检查 `all_special_tokens` 会漏掉。编码器把完整 added vocabulary、special tokens 和工具协议标记合并，对消息的字符串、键、嵌套工具参数与 JSON 文本递归检查，例如 `<|im_start|>`、`<|im_end|>`、`<|endoftext|>`、`<tool_call>`、`<tool_response>` 及闭合标记。

检测到保留标记就记录拒绝，不删掉后伪称原始轨迹仍完整。可信模板负责生成这些控制标记；同源工具 Schema 由构造器提供，不能替换成外部随意上传的 Schema。这里防止的是已知协议边界注入，不是自然语言提示注入的完整语义防御。

## 7. 为什么今天没有可训练的偏好对

`preference_audit` 对固定 reference/no_retry 每任务各一个轨迹重新回放，核对真实返回、完整性与最终状态。只有 **train 中 reference 严格成功、no_retry 真实失败** 才可标为训练偏好候选；两边都成功不凭空判断谁更好，不把人为负对照当模型失败。

这批输入中 32 个任务两边均成功；4 个差异来自 test 的故障恢复场景，因此记录为 `heldout_not_training`，**train 可用偏好对为 0**。不能为了演示 DPO 把这 4 个测试任务移入训练，也不能制造一个失败策略填数。本轮只导出审计决策，未执行 DPO 或偏好训练。

## 8. 按顺序亲手运行

下面命令供手动复现；本次正式执行的完整参数、时间和退出码保存在[克隆记录](../reports/runs/day4-clean-clone/run.json)与[正式记录](../reports/runs/20261207T122854613770+0800-day4/run.json)。首先进入本机仓库；其他机器替换目录，使用 Windows x64 Python 3.14。安装器会创建或检查仓库 `.venv`，无需手动激活：

```powershell
Set-Location D:\learning\interview_prep\projects\AgentPostTrain
python scripts/setup_day4.py
.venv/Scripts/python.exe scripts/fetch_tokenizer.py
.venv/Scripts/python.exe scripts/run_day4.py --output reports/runs/day4-manual
```

安装和下载使用显式可信 CA，默认 Git 安装目录中的 `ca-bundle.crt`；机器路径不同时通过 `--ca-bundle` 指定有效 CA，不关闭 TLS 验证。它们保存独立日志；下载只允许固定的八个文件。`run_day4.py --output` 必填，输出目录必须尚不存在；需要再次运行时改用新目录。它正常返回 0，配置/读取/处理异常返回 2，可用 `$LASTEXITCODE` 查看。

主要输出及阅读次序：

| 输出 | 先检查什么 |
| --- | --- |
| `summary.json` | 输入及 tokenizer 哈希、实际计数、拒绝原因和未训练声明 |
| `conversations.train/validation/test.jsonl` | split 未混用、消息顺序正确、私有信息未进入 prompt |
| `train.examples.jsonl` | 只有 train；目标类型、渲染文本、token/label/attention 对齐 |
| `encoding.decisions.jsonl` | 每个回合接受或拒绝的具体原因；不得只报告成功样本 |
| `collator_probe.json` | 最短/最长样本右侧 padding，pad 的 attention=0、label=-100 |
| `loss_diagnostic.json` | 解析 CE 及忽略位置扰动检查，不能解读为模型 loss |
| `preference.decisions.jsonl` | 同分不强配，held-out 差异不训练 |
| `review_samples.json` | 人工检查最短/最长样本的真实渲染与 mask；状态仍是 pending |

先看输入，再看 rendered text，最后按 token 检查 labels。机器测试通过不能代替人工审查输出语义与训练适用性；本轮人工训练样本审核尚未完成。

## 9. 如何留下可查证据

开发归档可以运行：

```powershell
.venv/Scripts/python.exe scripts/record_day4.py --allow-dirty
```

开发记录标明 dirty 并保存真实源文件快照。正式运行使用干净的代码 A：

```powershell
.venv/Scripts/python.exe scripts/record_day4.py
```

[归档器](../scripts/record_day4.py)记录全套测试、Day 2 演示、Day 3 行为回归、Day 4 准备与骨架检查的原始 stdout/stderr 和退出码，前后复核源码。Day 3 回归要求非汇总产物逐字节一致；summary 只允许更新 `source_sha256`，其余行为字段必须一致，并单独核对新源码哈希。失败、超时也保留记录，不能改 JSON 为成功。

本轮正式复验流程是：开发成功 → 提交并推送代码 A → [verify_day4_clone.py](../scripts/verify_day4_clone.py) 从远端新克隆 A、新虚拟环境、新下载官方 tokenizer → 在干净克隆内执行 `record_day4.py` → 比较开发与正式准备产物哈希 → 将真实记录提交为 B。克隆器必填 `--code-commit`（40 位 A）、`--reference-run`（实际开发 run.json）、`--output`（新日志目录）、`--ca-bundle`；这些值必须来自本次真实运行，不能照抄未来占位结果。

本次[开发运行](../reports/runs/20261207T122709676080+0800-day4/run.json)明确记录 dirty 与源码快照，作为产物比较基准。[正式运行](../reports/runs/20261207T122854613770+0800-day4/run.json)于 2026-12-07 12:28:54.650735–12:28:59.211655（UTC+08:00）在新克隆中执行，绑定代码 A `61e58b3af15acb8eeecd4ae9d8dca7b08bb890c7`；开始时工作区干净，运行期间源码未变，146 项测试及所有阶段退出码为 0。[克隆核验](../reports/runs/day4-clean-clone/run.json)确认新环境、新 tokenizer 资产与 11 个准备产物逐字节一致，正式日志复制回主仓库后也一致。人工审阅仍是 pending；更多说明见[实验索引](experiments/README.md)。

## 10. 面试时怎样讲清楚

可以这样开场：“我先把工具调用轨迹从业务正确性验证延伸到训练输入正确性：回放确保 observation 和目标可信，消息构造隔离私有目标与未来回复，真实 Qwen tokenizer 校验模板边界，逐 assistant 回合只监督当前回答。当前做到了输入准备；尚未训练模型，因此没有模型成功率提升可以报告。”

| 追问 | 应说明的依据 |
| --- | --- |
| 为什么不对整段对话计算 loss？ | 工具和用户内容作为条件，不能混成 assistant 生成目标；历史 assistant 各有自己的目标回合 |
| `-100` 会让模型看不到 prompt 吗？ | 不会；loss labels 与 attention 独立，prompt 的 attention 为 1 |
| 为什么监督 EOS 却屏蔽换行？ | EOS 是本回合结束决策；结束后的模板换行不作为目标，边界由实际模板与 offsets 验证 |
| 能直接把用户和回答分别分词再拼接吗？ | 不能假设拼接后 token 边界一致；实际实现对完整模板分词并与官方 tokenize 路径核对 |
| 一条长轨迹多个例子会泄漏未来吗？ | 每例截在当前 assistant 回合，后续 tool/user 消息不可见；同任务始终在一个 split |
| 数据通过 L2 就可以直接训练了吗？ | 还需 tokenizer/mask 检查与人工 review；自然语言 text 未经独立语义质量评审 |
| 为什么 DPO 数据为 0？ | train 双方同分，真实差异只在 held-out；不能移动测试数据或捏造偏好 |
| 可复现是否意味着有效？ | 哈希重现验证实现和输入一致；模型能力必须由之后真实训练、独立评估证明 |

下一阶段先完成人工 review，确定训练模型权重身份和 revision、资源预算、精度、训练库与 causal loss 接口，再运行未经训练的模型基线与受控 SFT。原计划 15–20% 通用语料混合尚未实施；必须先确认语料许可、来源、去重和隔离，不能把这个比例写成已完成配置。需要真实候选与可训练偏好证据后再讨论 DPO；当前脚本成功率不能沿用成模型指标。
