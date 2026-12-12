# 从公开编码数据恢复 SFT 输入

这些命令在 AgentPostTrain 仓库根目录执行，适用于本组件合并后的源码。历史 clean run 中的 `tokenized_path` 是原机器绝对路径；公开仓库保留 `train.encoded.jsonl.gz`、`validation.encoded.jsonl.gz` 和原始 `run.json`，Arrow 数据目录由本入口重新创建。

使用 `requirements/completion-py313.lock.txt` 对应的独立训练环境。当前物理重建合同要求 datasets 4.0.0，以及与原 clean run 相同的 pyarrow 版本（此次实际为 26.0.1）。环境和模型下载沿用仓库既有入口；重建本身不加载 tokenizer 或模型，不执行训练，也不需要 GPU。

```powershell
$trainPython = 'artifacts/environments/completion-py313-training/Scripts/python.exe'
& $trainPython -B scripts/materialize_completion_sft.py --data-run reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution --output artifacts/reproduced-sft-data-v1
```

输出是新的 `artifacts/reproduced-sft-data-v1/tokenized` 和独立的 `run.json`。已存在的输出目录会被拒绝；失败记录和部分输出保留，重试需换新目录。入口先校验两份公开 gzip 的原 SHA，再读取完整数组，保留 split、行序、token、attention mask 和 labels。只把 JSON 的字段排列恢复为原 cleaner 建表时的 `input_ids, attention_mask, labels` 顺序，不重新分词、截断、重排样本或改写 fingerprint。

记录分别包含逻辑行身份、逐行有序 SHA 和物理 DatasetDict 文件 SHA。成功必须同时满足重新加载的逻辑数组一致，以及原 `tokenized_sha256` 中每一文件的 SHA 和完整文件集合一致。逻辑一致但 Arrow 字节不同不会被标为成功。此结果不保证其他 datasets/pyarrow 版本或平台也会生成相同字节。

若需要在新目录重新训练，先用合并并提交后的源码、既有校验通过的模型资产运行新的资源 profile。以下两条涉及真实 GPU；本次 CPU 实现验证没有执行它们：

```powershell
& $trainPython -B scripts/profile_completion_sft.py --data-run reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution --tokenized-directory artifacts/reproduced-sft-data-v1/tokenized --output reports/runs/reproduced-sft-profile-v1
if ($LASTEXITCODE -ne 0) { throw 'SFT resource profile failed; preserve its report and stop.' }
```

profile 会在 `reports/` 产生未跟踪报告，使工作树变脏。先确认实际成功且源码未变，再只提交本次报告；提交报告不会改变受绑定的实现文件。若还有其他未提交改动，先完成其正常处理，直到工作树干净，不能靠 `--allow-dirty` 绕过入口要求。

```powershell
$sftProfile = Get-Content -Raw reports/runs/reproduced-sft-profile-v1/run.json | ConvertFrom-Json
if ($sftProfile.status -ne 'completed' -or $sftProfile.exit_code -ne 0 -or $sftProfile.source_unchanged -ne $true) { throw 'A completed source-stable resource profile is required.' }
git add -- reports/runs/reproduced-sft-profile-v1
if ($LASTEXITCODE -ne 0) { throw 'Profile report staging failed.' }
git commit -m 'Archive reproduced SFT resource profile'
if ($LASTEXITCODE -ne 0) { throw 'Profile report commit failed.' }
if (git status --porcelain=v1) { throw 'Commit or otherwise resolve remaining changes before training.' }
& $trainPython -B scripts/train_completion_sft.py --data-run reports/runs/completion-unified-clean-v2/completion-unified-clean-v2-execution --tokenized-directory artifacts/reproduced-sft-data-v1/tokenized --profile-run reports/runs/reproduced-sft-profile-v1/run.json --output reports/runs/reproduced-sft-r16-lr1e4-v1 --rank 16 --learning-rate 1e-4 --epochs 2
```

`--tokenized-directory` 仅替换数据所在目录。没有该参数时仍读取历史路径；指定路径无效时不会退回历史目录。两条入口都校验原始物理清单，profile 与正式训练须使用同一解析后的目录。完整 LF config、数据 run SHA、profile 相关源码 SHA、包版本和原 shape coverage 门禁保留；不忽略 config 中的数据或模型路径来“兼容”旧 profile。新合同为 `lf-sft-resource-v3`，历史 v2 profile 不能授权这份新实现。原训练算法、预声明超参数、监督 mask 和训练/验证划分不变。

本次 staging 作者验证在 `controls-v1/run.json`：7 个 CPU 控制通过，CUDA 未初始化；测试拒绝 gzip 损坏、行序或监督变更、额外/篡改 Arrow 文件、错误版本、覆盖既有输出和不匹配 profile。`actual-reconstruction-v1/run.json` 记录实际公开数据 24 条训练、16 条验证重建，7 个原文件 SHA 全部相等。历史数据 run 和训练结果未修改；这些 CPU 结果不构成新的 GPU 资源 profile、完整训练复跑或精度结果。
