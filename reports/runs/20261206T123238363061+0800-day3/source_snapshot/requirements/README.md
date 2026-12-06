# 环境与依赖

当前六工具沙箱、Day 3 任务生成、脚本策略、真实回放、精确去重、离线指标、单元测试与 CLI 只使用 Python 标准库；日志归档和骨架检查另需 Git。无需 pip 安装、GPU、API Key 或模型权重。

本阶段实际验证环境为 Python 3.14.6 / Windows；源码以 Python 3.11+ 为语法基线，其他平台/解释器尚未逐一验证。具体补丁版本、操作系统、Git 与执行命令记录在每次 `run.json` 中。标准库随 Python 版本固定，因此当前没有虚构的第三方依赖锁文件。

本轮明确先完成离线可复现链路：API、BGE、LLM Judge、Qwen baseline 与 SFT/DPO/GRPO 模型实验均留待配置。未来训练与推理环境单独建立，验证后固定 PyTorch、CUDA、框架和模型 revision；不能从本阶段 CPU 数据/回放检查推断 GPU 或模型兼容性。

Day 3 的实际解释器、命令、退出码和源码版本以对应[实验记录](../docs/experiments/README.md)为准，不因沿用环境就预先宣称本次测试通过。
