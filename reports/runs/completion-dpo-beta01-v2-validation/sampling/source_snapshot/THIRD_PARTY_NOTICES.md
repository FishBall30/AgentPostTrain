# 第三方来源与许可

## Day 5 推理资产与参考方法

本阶段配置固定 `Qwen/Qwen2.5-1.5B-Instruct` revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`（Apache-2.0）与 `BAAI/bge-small-zh-v1.5` revision `7999e1d3359715c523056ef9478215996d62a620`（模型卡声明 MIT）。来源为各自 Hugging Face 官方发布页；本地保留模型卡及 Qwen 原 LICENSE，未将第三方权重提交 Git。Qwen 原始指令模型不称为本项目微调成果。

BGE 采用 [官方 Transformers 用法](https://huggingface.co/BAAI/bge-small-zh-v1.5) 的 CLS + L2 归一化和中文查询前缀；目录文档和检索查询均为本项目原创合成样例，非真实公司工具库。PyTorch CUDA wheel 来自 [PyTorch 官方索引](https://download.pytorch.org/whl/cu128/torch/)，其他依赖由官方 PyPI wheels 固定版本及 SHA-256。模型文件由官方固定 Git revision / LFS SHA 校验，再形成项目清单。

DPO、DeepSeekMath/GRPO、ReAct 和 PagedAttention 的方法归因见 [阅读笔记](docs/day5_reading_notes.md) 与 [推理教程](docs/day5_walkthrough.md)。算法练习自行实现，不复制 LeetCode 原题面或答案。

## Day 4 tokenizer/profile

实际使用 [Qwen/Qwen2.5-1.5B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) 的分词、聊天模板、配置与许可文件；该固定版本声明 Apache-2.0，原 LICENSE 随本地资产保存。没有下载模型权重或调用模型推理/训练。文件来源、官方 Git blob 与实际 SHA-256 见 [清单](data/manifests/qwen_tokenizer.json)。

模板执行和分词使用 Transformers 4.57.6、tokenizers 0.22.2、Jinja2 3.1.6；完整依赖和 wheel 哈希见 [环境锁](requirements/day4.lock.txt)。本仓自行实现消息转换、监督位置、批次 padding、偏好资格核验与证据归档，不声称自行实现 Qwen tokenizer 或基础模型。原始固定版模板保留，不复制改写模板后冒称官方模板。

本仓库的 MIT 许可适用于本仓库有权许可的原创代码与文档，不改变第三方代码、数据、模型或输出的许可。

Day 1 尚未复制第三方实现、下载模型权重或纳入原始数据集。README 中提到的模型与框架是候选方案，不代表已经集成。

Day 3 离线版本仍只使用 Python 标准库。任务、商店状态、固定用户回复与负对照由本项目原创脚本生成；没有复制真实订单、下载模型或调用第三方模型服务。已记录 AI 辅助编写与审查，不能将这些脚本轨迹宣传为真实用户数据或 LLM 采样。

引入资源时记录以下实际信息，再公开允许分发的部分：

| 资源 | 官方来源 | 固定版本/revision | 许可证/使用条款 | 本项目用途 | 是否允许再分发 |
| --- | --- | --- | --- | --- | --- |

数据和权重优先通过官方获取脚本与版本清单复现，不直接提交到 Git。
