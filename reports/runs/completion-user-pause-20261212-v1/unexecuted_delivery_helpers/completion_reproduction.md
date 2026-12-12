# 从新 checkout 开始复现

下面的路径都相对于 AgentPostTrain 仓库根目录。历史 `run.json` 中的绝对路径是当时实际运行位置，保留原字节；不要批量替换这些路径后还声称文件哈希没变。复现分成三个目标：读取原始证据、使用同一公开适配器推理、从公开编码数据重新训练。后两者会产生新的运行记录，不承诺 CUDA 采样逐 token 或训练权重逐位一致。

## 1. 克隆、确认版本和证据

```powershell
git clone https://github.com/FishBall30/AgentPostTrain.git
Set-Location AgentPostTrain
git log -5 --oneline
git status --short
```

首先阅读 `reports/completion_results.json`、`reports/completion_requirement_evidence.json` 和 `docs/completion_walkthrough.md`。汇总中的 `inputs_sha256` 指向真实原始日志；源码 A 说明执行了什么，产物提交 B 说明哪些结果已公开。`working_tree_clean=false` 的记录明确保留运行时源码清单，不能只用 HEAD 代替实际文件身份。失败、停止、未知退出的记录与成功记录一起保存。

本仓库包含模型自己生成的公开动作 JSON、工具输入输出和合成环境状态，不包含模型的私有思维链。原始请求中的账户、订单、库存与通知均为合成数据，没有真实支付或消息发送。

## 2. 建立独立训练环境

实测训练环境为 Windows x64 / CPython 3.13.14 / torch 2.14.0+cu130，具体 wheel 哈希在 `requirements/completion-py313.lock.txt`。先安装可用的 CPython 3.13；以下 `py -3.13` 是 Windows Python Launcher 的调用形式，没有 launcher 时替换为该解释器的实际路径。

```powershell
New-Item -ItemType Directory -Force artifacts/wheels | Out-Null
$torchWheel = 'artifacts/wheels/torch-2.14.0+cu130-cp313-cp313-win_amd64.whl'
curl.exe --fail --location --output $torchWheel 'https://download-r2.pytorch.org/whl/cu130/torch-2.14.0%2Bcu130-cp313-cp313-win_amd64.whl'
if ($LASTEXITCODE -ne 0) { throw 'Torch download failed; preserve the partial file.' }
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $torchWheel).Hash.ToLowerInvariant() -ne 'a980c9af25fbe3f5d8cf3880dd66628bcb45ad5aaf82ee380fd04f35d5e2e96b') { throw 'Torch SHA mismatch.' }
py -3.13 scripts/setup_completion_py313.py --torch-wheel $torchWheel --output reports/runs/reproduce-environment-v1
if ($LASTEXITCODE -ne 0) { throw 'Environment setup failed; inspect its raw logs.' }
$trainPython = 'artifacts/environments/completion-py313-training/Scripts/python.exe'
& $trainPython -m pip --isolated install --require-hashes --only-binary=:all: --index-url https://pypi.org/simple --cert 'C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt' -r requirements/completion-tensorboard.lock.txt
if ($LASTEXITCODE -ne 0) { throw 'TensorBoard dependency installation failed.' }
& $trainPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
```

安装器拒绝覆盖已有环境。示例 CA 路径须对应本机可信证书包，不关闭 TLS 校验。上面是安装入口与固定来源，并不表示每一台 Windows 机器都已验证；实际适配范围以仓库已有安装日志和本机重新运行结果为准。

## 3. 下载并验证固定基座

```powershell
& artifacts/environments/completion-py313-training/Scripts/hf.exe download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir artifacts/download-cache/qwen7b
if ($LASTEXITCODE -ne 0) { throw 'Pinned base model download failed.' }
& $trainPython -X utf8 -c "import sys,json,shutil;from pathlib import Path;sys.path.insert(0,'src');from agentposttrain.model_assets import verify_model;m=json.loads(Path('data/manifests/completion_qwen7b.json').read_text(encoding='utf8'));src=Path('artifacts/download-cache/qwen7b');dst=Path('artifacts/models/qwen7b');dst.mkdir(parents=True,exist_ok=False);[shutil.copyfile(src/e['path'],dst/e['path']) for e in m['files']];verify_model(dst,'data/manifests/completion_qwen7b.json');print('All declared model files match.')"
if ($LASTEXITCODE -ne 0) { throw 'Base model manifest verification failed.' }
```

该基座约 15.23 GB，下载缓存与复制后的模型目录合计需要约两份空间，模型目录不入 Git。HF 下载目录会包含缓存元数据和其他上游文件，所以仅复制清单中的 13 个文件到新的正式目录；校验器拒绝正式目录中多出的文件。上述验证包括分词器、配置和权重，模型名称相同不够。BGE 如需重跑清洗或检索，使用 `scripts/fetch_day5_models.py --model bge`，沿用 `data/manifests/day5_bge.json` 的版本和文件哈希；不要加仅用于维护的 `--resolve-manifests` 来重写原固定清单。

## 4. 不运行模型也能重建真实 SFT 输入

先按 [公开编码输入重建说明](portable_sft_data.md)运行 `materialize_completion_sft.py`。它从公开 gzip 恢复真实 24 条 train / 16 条 validation 的完整 token、attention mask 与 labels，在固定 datasets 4.0.0 / pyarrow 26.0.1 中重建 7 个原 Arrow/元数据文件并逐个比较原 SHA。它不重新生成答案、不重新分词、不调整标签。

逻辑行相同与 Arrow 文件字节相同是两个检查；本次两者均实际通过。环境变化导致只有逻辑一致时，入口仍拒绝称作同一物理数据集。不要修改历史 clean run 里的 `tokenized_path`，给训练/profile 显式使用 `--tokenized-directory artifacts/reproduced-sft-data-v1/tokenized`。

## 5. 从新训练运行建立新的链路

首先提交源码、安装日志与重建日志，并确认工作树干净。新源码下必须先完成新 SFT 资源 profile，具体命令见 `portable_sft_data.md`；旧 source/profile 不能给新实现自动背书。profile 是有丢弃更新的有限资源实验，不是四臂训练中的额外 epoch。

正式 SFT 固定四个组合：rank16/32 × lr1e-4/2e-5，alpha=2r、两 epoch、相同数据/种子/累积8。每次运行使用新的输出目录，成功后提交其日志，再开始下一条。选择器用 `scripts/select_completion_model.py --stage sft --run <四个实际run.json分别传一次> --output <新目录>`；它按共同验证 CE、较低 rank、较低 learning rate 的固定顺序选择。

随后用这个**新选中 SFT** 运行 `record_completion_vllm.py --operation preferences`，子参数 `--sft-run <新选中SFT的run.json>`。默认固定 65 train + 26 validation、每任务 N=4、temperature=0.8。新 SFT run 与历史 run 的哈希通常不同，不能直接拿原 22/6 偏好对通过绑定检查；重新采样得到多少合法对，就如实使用多少，不能补造输家或移动验证数据。

有非空合法偏好后，`train_completion_lf_dpo.py --profile-only --beta 0.1 --epochs 2 --sft-run ... --preferences ...` 先执行资源探针；成功、源码不变、日志提交后，两条正式训练分别 `--beta 0.1` / `--beta 0.2`，其余配置与起点一致，并显式绑定 `--profile-run`。当前资源合同含正式 prepared dataloader 前八行的两个实际累积窗口，训练自身还逐微批核对顺序；这不保证所有序列在独立显存里运行。

每个 beta 的 epoch checkpoint 依偏好 validation loss 选择；两个 beta 之间必须对同一完整 100 validation 任务运行，再用 DPO selector，不能直接比较不同 beta 缩放后的 loss。GRPO 从同一个选中 SFT 开始，固定 8 steps / 每组4动作，使用预声明末 checkpoint，不能拿最终 test 反选。

新链路会产生自己的模型、时间、原始输出、分母与哈希。原完整正式命令可从 `reports/runs/completion-post-sft-chain-v3/run.json` 与 `completion-final-evaluation-chain-v1/run.json` 的 `steps[].command` 审查；其中本机绝对路径是历史执行证据，不是新机器需要照抄的目录。

## 6. 公开适配器与本机服务

最终所选 DPO 的 Release 入口、文件 SHA、实际下载复核及许可证在 `reports/completion_adapter_release.json`。下载并校验后，使用解压目录中的原 `adapter_config.json` 和 `adapter_model.safetensors`；不要为了改路径重写它们还声称与被评测适配器字节相同。加载时显式提供已验证的基座目录。

服务使用另一个独立环境，参见 `practice/vllm_local/README.md`；不能把它的 Transformers 5.22.2 混装到训练环境中。准备好该目录的 runtime 后，在仓库根运行：

```powershell
& $trainPython -X utf8 scripts/record_completion_vllm.py --server-python practice/vllm_local/runtime/python.exe --server-script practice/vllm_local/serve_raw.py --adapter artifacts/downloaded-selected-adapter --operation sample --split test --limit 200 --temperature 0 --enable-prefix-caching --output reports/runs/reproduced-selected-dpo-test-v1
```

这是一次新的完整模型评测；启动前工作树必须干净，输出目录必须不存在。录制器只启动和清理自己拥有的 loopback 服务进程；服务校验基座与适配器身份，每次请求显式绑定 LoRA，没有静默回退基座。发布的适配器是本项目的小样本合成工具学习实验，不是生产交易系统或通用质量保证。

吞吐复现使用 `practice/vllm_local/record_probe.py --model artifacts/models/qwen7b --adapter artifacts/downloaded-selected-adapter --quantization bitsandbytes --dtype bfloat16 --memory 0.75 --context 4096 --startup-seconds 300 --output <新的报告目录>`，由该目录的 `runtime/python.exe` 执行。固定 1 次预热、并发1/4各16请求、每次最多64输出 token、prefix cache关闭。比较使用实际输出 token / 完整批次墙钟，不能把它写成未测的 Transformers 加速比或 PagedAttention 单独的因果收益。

## 7. 读懂一次运行是否完成

进程退出0只是必要条件。还需检查子 run 为 completed、源码前后哈希相同、固定任务数完整、模型/适配器身份一致、原始请求响应齐全。业务任务失败仍可能是正确完成的实验，应保留在成功率分母中。中断的 running/未知 exit 不改成伪造成功；下一次运行使用新目录及明确恢复策略。

所有测试和实验日志描述程序做到了什么，不代替你的闭卷实现或面试表现。建议从一个真实失败任务开始：找到它的 public request → 模型原始 JSON → 参数来源校验 → 实际工具 trace → 最终判定，再用相同方法读一条成功任务。
