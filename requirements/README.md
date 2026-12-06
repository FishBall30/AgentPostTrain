# 环境与依赖

当前六工具沙箱、单元测试、演示、Schema 导出与归档器只使用 Python 标准库；日志归档和骨架检查另需 Git。无需 pip 安装、GPU、API Key 或模型权重。

本阶段实际验证环境为 Python 3.14.6 / Windows；源码以 Python 3.11+ 为语法基线，其他平台/解释器尚未逐一验证。具体补丁版本、操作系统、Git 与执行命令记录在每次 `run.json` 中。标准库随 Python 版本固定，因此当前没有虚构的第三方依赖锁文件。

未来训练与推理环境单独建立，验证后固定 PyTorch、CUDA、框架和模型 revision；不能从本阶段 CPU 测试推断 GPU 兼容性。
