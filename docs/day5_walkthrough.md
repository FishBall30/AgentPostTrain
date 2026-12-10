# Day 5：真实模型推理与受约束的 Agent 运行时

Day 5 是冲刺阶段，实际实施日期为 2026-12-10。此前用户选择先做离线可复现版本，本次已明确授权本机 GPU 推理。项目当前用固定版 Qwen2.5-1.5B-Instruct 原始指令模型，**尚无本项目训练出的 SFT/DPO 权重**。本文描述实现；具体运行次数、成功率、耗时和提交身份以当天归档实验为准。

## 1. 先明确完整任务与前置缺口

原总计划 Day 5 包括 vLLM、Planner、记忆、工具检索、论文笔记、项目展示、算法练习、推荐导学和产品体验。当前实际条件是 Windows、本机 RTX 5070 Ti Laptop 约 12 GB 显存、没有 WSL/Linux/Docker。本阶段可实施真实 Transformers GPU 推理，但 vLLM 的真实服务与吞吐对照仍需 Linux。平台限制来自 [vLLM 官方 GPU 安装文档](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)。

| 原任务 | 本次交付对象 | 完成边界 |
| --- | --- | --- |
| 微调模型接 vLLM | HTTP 适配器、Linux 启动入口、真实本地 Transformers 后端 | 无微调权重、无 Linux，不能写已部署 vLLM |
| Plan-and-Execute | 结构化有向无环计划、受约束执行器、真实沙箱与回放 | 模型计划可能无效；保留失败 |
| 滑窗与摘要 | full/window/summary 三模式及可追溯状态摘要 | 摘要是确定性抽取，不是 LLM 摘要 |
| 50+ 工具 BGE Top-K | 54 份原创能力文档的真实 BGE 检索 | 6 个可执行工具 + 48 份发现阶段干扰文档；未实现 54 个工具 |
| 架构图与消融 | README 流程图、五组推理对照、原始响应和回放指标 | 无训练，不能制造 Loss/Reward 曲线或 Baseline/SFT/DPO 提升表 |
| 三篇论文 | [阅读笔记](day5_reading_notes.md) | 核验指定章节，不声称复现论文结果 |
| 算法五组题 | [六个实现及独立验证](day5_algorithms.md) | 代码完成不等于本人已能手写 |
| 推荐导学、STAR 和产品体验 | [讲稿与体验模板](day5_interview.md) | 豆包、猫箱各 40 分钟须本人真实体验填写 |

Day 3/4 的待办仍在：模型生成大规模轨迹、独立测试扩容、训练数据人工审核、通用语料混合、LoRA/SFT/DPO、真实训练曲线。不能把本次推理改进视为这些前置工作已经完成。尤其 train 偏好对为零，不能把 test 的四个差异挪去训练。

## 2. 请求如何变成真实可验证的行动

顺着 [runtime.py](../src/agentposttrain/runtime.py) 阅读：

1. Harness 持有初始沙箱、故障和固定用户回复；模型只能收到公开请求、已知槽位、幂等键及已发生的观察。task 的 split、goal、fixture、故障安排、未来回复均不进入提示。
2. Planner 输出 `steps`，每步包含 `step_id`、`goal`、`tool`、`depends_on`。这是一份对外可检查的执行计划。执行前检查结构、工具白名单、依赖和循环。
3. Executor 每次只输出一个 JSON 动作：调用工具、反问补参、或结束。JSON 解析通过不等于业务正确，还要经过动作合同、步骤依赖、工具参数及沙箱自身检查。
4. 工具在真实 Python 沙箱执行，返回写入轨迹。调用成功才可推进对应步骤；失败仍保留观察，受调用与重复次数预算约束。提交响应不确定时，必须保留原请求参数与幂等键。
5. 最后用 Day 3 独立初始状态再次回放。最终状态、事实、参数来源及协议全部通过才算任务成功；模型自称“完成”不会使指标变成成功。

计划错误、JSON 错误、生成截断和预算耗尽也是实验结果。执行器不会调用 reference 策略替模型补完任务。单元测试的脚本后端与正式模型后端在记录中有不同身份。

## 3. 为什么只用滑动窗口可能出问题

假设前面已产生报价 `Q1`，随后 `apply_change` 报 `EXECUTION_UNKNOWN`。如果窗口丢掉这两条观察，模型可能重新报价或换一个幂等键，形成重复提交风险。

[memory.py](../src/agentposttrain/memory.py) 按“assistant 动作 + 实际回复”整体保存，避免截断成孤立工具结果。`summary` 模式在窗口之外保存公开槽位、最近工具观察、尚未确认的提交参数和来源 pair index。工具文本始终是低信任数据，不升级成系统指令。摘要提取器不读取最终目标，也不猜尚未获得的参数。

`full` 保留全部历史，`window` 只保留窗口，`summary` 加上结构化状态；三者都受后端上下文上限约束。窗口限制是交互对数，不是严格 token 数上限。后端还会实际 tokenize 并拒绝超长请求；不会偷偷截断。

配置 `max_context_tokens=8192` 是输入加生成的总上限；预留 `max_new_tokens=512` 后，实际输入最多 7680 tokens。

## 4. BGE 检索为什么不能充当执行权限

[retrieval.py](../src/agentposttrain/retrieval.py) 使用固定版 `BAAI/bge-small-zh-v1.5`，按官方用法取最后一层 CLS 向量、L2 归一化。查询添加官方中文检索前缀，文档不加；余弦相似度排序，平分按工具 ID 排序。[BGE 官方说明](https://huggingface.co/BAAI/bge-small-zh-v1.5)

$$s(q,d)=\frac{q^\top d}{\|q\|_2\|d\|_2}$$

54 份文档刻意包含快递、发票、优惠券、保修等邻近能力。先取 Top-6，再过滤掉当前未实现的能力，**不补回漏召工具**。模型只能使用检索实际提供的可执行 schema。召回漏掉必要工具，应在实验中体现为失败或能力不足；不能用隐藏规则悄悄把正确工具塞回来。

12 条固定单工具查询用于检索 Recall@6；它们是原创合成工程夹具。Agent 任务成功率来自另一个完整执行与回放过程，两种分母不能混用。当前库很小，暴力矩阵点积足够；没有宣称实现 FAISS 大规模 ANN 服务。

## 5. 推理后端与 vLLM 的关系

[inference.py](../src/agentposttrain/inference.py) 的两个后端都返回严格 JSON 动作。工具 schema 放入 runtime 系统消息，避免 Qwen 原生 `<tool_call>` 模板与本项目 JSON 动作协议互相冲突。

**与 Day 4 训练输入的接口差异必须保留。** Day 4 数据通过官方原生 `tool_calls` 模板监督；本阶段是提示驱动的 JSON 动作协议，增加了 `step_id` 等运行时字段。因此不能声称“把 Day 4 数据训练出的权重接来就已验证兼容”。后续需要选择并固定一种接口：为原生工具输出增加经过测试的规范化适配器，或重新生成与 JSON 动作一致的训练消息和 labels，并另存数据版本与回归证据。当前未做这些训练，也没有修改旧 Day 4 标签来掩盖差异。

- 本地后端：固定 Qwen revision 和 safetensors SHA-256；CUDA BF16、greedy、关闭训练、固定 seed；拒绝自动联网加载代码或 CPU 回退。保存真实输出、token 数、延迟、终止原因和解析错误。
- HTTP 后端：OpenAI-compatible `/v1/chat/completions`，固定模型名、超时和响应大小，验证 TLS，拒绝重定向和静默重试。API Key 只从指定环境变量读取，不写入日志。
- `serve_day5.py`：Linux vLLM 启动入口，默认只输出通过检查的启动命令；`--launch` 才启动。本机 Windows 返回明确的阻塞状态，而非虚假的服务成功。

PagedAttention 将每个序列的 KV cache 组织成逻辑块，映射到物理块，降低连续大块内存预分配及碎片造成的浪费；配合调度可容纳更多并发请求。它不保证单请求延迟必然更低。公平比较还要固定模型、精度、输入/输出长度、并发、预热、采样和计时区间。本次顺序客户端延迟不能替代 vLLM 吞吐或流式 TTFT。[vLLM 原始论文](https://arxiv.org/abs/2309.06180)

## 6. 如何运行和核对证据

本机资产与环境已经配置完成。先阅读[正式实验](experiments/20261210T225753216064+0800-day5.md)和[三个真实失败](bad_cases.md)，再复跑冻结代码。以下输出目录必须尚不存在：

```powershell
Set-Location D:\learning\interview_prep\projects\AgentPostTrain
.\.venv-day5\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe scripts/verify_day5_clone.py --code-commit 466b946ade1f26bbd496d60df194062f68ebd56b --output reports/runs/day5-recheck-01
```

若在新的 Windows/Python 3.14 克隆中从零准备资产，使用真实解释器，避免失效的 WindowsApps alias。以下解释器与 CA 路径是本机真实值，其他机器须替换为实际安装路径。大文件分块下载的原始失败须保留；已有通过校验的资产无需重新下载。

```powershell
$day5Python = 'C:\Users\43441\AppData\Local\Python\pythoncore-3.14-64\python.exe'
$day5Ca = 'C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt'
& $day5Python scripts/download_day5_ranges.py --asset torch --deadline-seconds 7200 --output reports/runs/day5-download-torch
& $day5Python scripts/download_day5_ranges.py --asset qwen --deadline-seconds 7200 --output reports/runs/day5-download-qwen
& $day5Python scripts/setup_day5.py --ca-bundle $day5Ca
.\.venv-day5\Scripts\python.exe scripts/fetch_day5_models.py --output reports/runs/day5-model-assets
.\.venv-day5\Scripts\python.exe scripts/fetch_tokenizer.py --ca-bundle $day5Ca --output reports/runs/day5-tokenizer-assets
.\.venv-day5\Scripts\python.exe scripts/record_day5.py --allow-dirty --split train --limit 3
```

最后一行是开发检查，明确记录 dirty 与源码快照；正式复现使用上方新克隆入口（也可由 `$day5Python` 启动它）。Day 4 回归需要单独的 tokenizer 资产目录，所以不能省略 `fetch_tokenizer.py`。每条命令后检查 `$LASTEXITCODE`，失败时先读对应 run.json，不继续把失败当作安装完成。范围下载只有在原运行已经终止后，才可用 `--resume-run <旧run.json>` 配合新的 `--output` 复用重新验哈希的完整块。

未来有 Linux vLLM 服务后，同一实验入口可使用 `--backend http --base-url http://127.0.0.1:8000/v1`；密钥用 `--api-key-env` 指定环境变量名。客户端验证模型名与响应协议，但不能仅凭服务自报模型名证明远端权重身份，仍需保存服务启动、版本与权重校验记录。

`.venv-day5` 与 Day 4 tokenizer 环境分开。输出目录必须不存在。首次解析清单仅由开发者使用 `--resolve-lock` / `--resolve-manifests`，正常复现只接受仓库固定的依赖及模型清单。权重、虚拟环境与下载块均不提交 Git；清单、源码、原始日志和实际输出提交。

五组实验写在 [固定配置](../configs/day5.json)，每组同样的 12 个 test 任务、预算、模型和解码配置，不挑每任务最好的一次。先在 train 子集检查工程连通性，再冻结代码并做正式评测。失败计入分母，短轨迹导致 token 更少时不能直接解释成效率提升。

开发期已在同一 train 三任务子集真实运行两次，每组每次均为 0/3。首轮模型照抄混合阶段提示中的澄清示例；唯一一次提示调整是在 system 末尾按当前阶段追加明确约束，保持角色、记忆、预算和门禁不变。第二轮开始产生实际工具调用，但仍有 JSON 格式、参数来源和重复执行失败。两轮完整输出与源码快照均保留；这是 train 内的提示开发，不是正式测试收益，也不说明模型已经学会这些业务。

沿用的工具Schema率和无来源参数率是**保存轨迹的回放口径**，不能当作未过滤模型输出的准确率。运行器可能在工具执行前就拒绝不合法动作，甚至尚未形成完整轨迹；这些问题要同时看`stop_reason`、`backend_calls.error_code`与原始响应。分母为零时保持null，不能解释为“零幻觉”。严格单次任务成功率包含全部选定任务，更适合做这一小规模端到端对照。

正式流程是：代码提交 A → 远端新克隆 → 新环境 → 资产重新验哈希后复用 → 全量测试及模型评测 → [13项证据审计](day5_audit_contract.md) → 结果提交 B。新克隆验证不宣称再次从网络下载同一模型；也不要求不同 GPU/驱动的生成逐字节一致。原始日志、失败记录和源码身份比一张好看的汇总表更重要。

## 7. 面试追问的回答落点

“Planner 为什么可能变差？”多一次生成、多一种格式和依赖出错机会。只有实际消融能判断收益，不能预设更复杂一定更好。

“摘要会幻觉吗？”此版没有自由文本生成摘要，而是抽取已发生的结构化事实；仍需验证提取逻辑、来源关联、状态更新和输入边界。若换 LLM 摘要，要另外评估信息遗漏与错误引入率。

“检索命中就能执行吗？”不能。检索决定可见候选，可信工具注册表决定执行权限，参数校验决定请求是否合法，沙箱决定状态变更能否提交。

“幂等与重试是一回事吗？”不是。重试是再发一次请求，幂等是相同业务标识和相同 payload 不重复产生副作用；超时不证明服务没执行。

“你的提升有多大？”从正式日志报同任务、同模型的各组分子和分母；若结果不好就说明失败类型及下一步假设。本项目当前不支持声称 SFT/DPO 提升、生产高并发性能或 200 条独立任务泛化。
