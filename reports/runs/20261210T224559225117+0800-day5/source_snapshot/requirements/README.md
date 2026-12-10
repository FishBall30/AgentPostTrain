# 环境与依赖

## Day 5 独立 GPU 推理环境

`scripts/setup_day5.py`管理`.venv-day5`，与下方 Day 4 环境隔离。目标是 Windows x64 CPython3.14、PyTorch2.11.0+cu128、Transformers4.57.6、真实 CUDA BF16，运行前需通过实际 GPU matmul 探针。完整环境以`day5.lock.txt`及真实安装日志为准；首次由开发者解析锁，正常安装使用固定版本/官方wheel SHA-256。

若`artifacts/wheels/torch-2.11.0+cu128-cp314-cp314-win_amd64.whl`存在，脚本先核验官方SHA，再写本次有效安装锁复用该文件；主锁仍保留官方URL。不把CPU推理或另一个仓库环境冒充目标GPU环境。系统裸`python`可能是不可执行的WindowsApps alias，可从真实Python安装路径或原`.venv/Scripts/python.exe`启动安装脚本。

本机原生Windows无法运行vLLM；Linux服务环境须另固定平台对应依赖，不能把Windows CUDA wheel锁拿去Linux。已有Linux服务可使用HTTP客户端协议；没有把HTTP fixture当作真实vLLM。

## Day 4 tokenizer 环境

Day 4 使用本仓独立 `.venv`：Windows x64 / Python 3.14.6、Transformers 4.57.6、tokenizers 0.22.2、Jinja2 3.1.6。完整 20 项传递依赖与官方 wheel SHA-256 见 [day4.lock.txt](day4.lock.txt)。没有安装 torch、TensorFlow、Flax 或下载模型权重；仅验证实际聊天模板、分词和训练输入数组。

```powershell
python scripts/setup_day4.py --ca-bundle 'C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt'
.venv/Scripts/python.exe scripts/fetch_tokenizer.py --ca-bundle 'C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt'
```

两脚本支持 `--output <新日志目录>`，保留真实时间、退出码、安装/获取输出和执行文件快照；TLS 验证保持启用。正常复现使用已有锁文件，不使用维护参数 `--resolve-lock`。固定 tokenizer/profile 来自 `Qwen/Qwen2.5-1.5B-Instruct`，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`；8 个文件放在 ignored `artifacts/tokenizers/qwen2.5-1.5b-instruct`，加载时逐文件核验、只读本地、不执行远端自定义代码。

这是为离线数据准备选定的格式 profile，不是已运行的 1.5B 模型实验。权重、LoRA 参数、训练资源、预算、真实评测仍留待后续配置。改变 tokenizer/profile 或聊天模板必须重新生成数据，不能沿用旧 token IDs。

## Day 2 / Day 3 历史环境

六工具沙箱、Day 3 任务生成、脚本策略、真实回放、精确去重、离线指标、原有单元测试与 CLI 只使用 Python 标准库；日志归档和骨架检查另需 Git。旧功能无需 pip 安装、GPU、API Key 或模型权重。

本阶段实际验证环境为 Python 3.14.6 / Windows；源码以 Python 3.11+ 为语法基线，其他平台/解释器尚未逐一验证。具体补丁版本、操作系统、Git 与执行命令记录在每次 `run.json` 中。标准库随 Python 版本固定，因此当前没有虚构的第三方依赖锁文件。

本轮明确先完成离线可复现链路：API、BGE、LLM Judge、Qwen baseline 与 SFT/DPO/GRPO 模型实验均留待配置。未来训练与推理环境单独建立，验证后固定 PyTorch、CUDA、框架和模型 revision；不能从本阶段 CPU 数据/回放检查推断 GPU 或模型兼容性。

Day 3 的实际解释器、命令、退出码和源码版本以对应[实验记录](../docs/experiments/README.md)为准，不因沿用环境就预先宣称本次测试通过。
