# 第三方来源与许可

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
