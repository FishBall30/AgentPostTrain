# 本机 Windows vLLM 实测

这是 **aivrar 社区 Windows 构建**的实际运行记录，不是官方 Linux 部署验收。
本机没有可用 WSL；原规划的 Linux 服务身份仍须单独说明。准备过程未升级驱动、修改系统 PATH 或运行厂商安装批处理。

## 已完成的真实探针

`runs/api-probe-v2/run.json` 记录 2026-12-11 23:32:03 至 23:33:21（北京时间）的实际运行。模型为官方 `Qwen/Qwen2.5-1.5B-Instruct`，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，权重 SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`。

| 条件 | 实际请求 | 输出 token | 实测总输出吞吐 | 请求延迟中位数 | 样本最大延迟 |
|---|---:|---:|---:|---:|---:|
| 并发 1 | 16 | 1,024 | 32.4522 token/s | 1.9587 s | 2.0614 s |
| 并发 4 | 16 | 1,024 | 119.9600 token/s | 2.0388 s | 2.4382 s |

启动耗时 33.1174 秒，另有 1 次预热，不计入上表。每个请求最大输出 64 token；本次全部达到长度上限，因此这不是回答质量或任务成功率评测。使用同一服务、同一组编号提示、temperature=0、FP16、上下文 2,048、prefix caching 关闭；没有训练适配器、量化、HTTP 流式 TTFT 或 Transformers 对照。16 个样本的 nearest-rank P99 恰好等于最大值，不能据此估计生产长尾延迟。并发 4 增加的是总吞吐，不表示单个请求延迟下降。

环境：portable CPython 3.13.14、torch 2.14.0+cu130、vLLM 0.34.0、Transformers 5.22.2、triton-windows 3.8.0.post29；RTX 5070 Ti Laptop 12 GB。真实模型/源码运行前后哈希一致。服务只监听 `127.0.0.1:18731`，录制器结束时清理了自己启动的父子进程；服务不作为常驻后台程序保留。

## 复现

在 Windows PowerShell 中，以本目录为当前目录，已有可用 Python 执行：

```powershell
python prepare.py --stage assets
python prepare.py --stage install
& ./runtime/python.exe -m unittest test_ranges -v
& ./runtime/python.exe record_probe.py --model <已校验的本地Qwen目录> --output runs/api-probe-new
```

`prepare.py` 使用独立 `runtime/`，下载数 GB 文件；每次产生新的日志目录，已有输出不会覆盖。当前 CA 路径是本机 Git for Windows 的证书包，其他机器应显式配置正确的 CA。模型需要先按 AgentPostTrain 的 `data/manifests/day5_qwen.json` 获取并校验；不使用外部推理 API。模型资产及环境不纳入 Git。

`vendor/manifest.json` 固定了社区 HTTP launcher 的 commit、Git blob 和 SHA-256，原 MIT LICENSE 随源码保留。它通过单个调度任务持有同步 vLLM engine，按 request_id 分发结果；这和 Linux 的 AsyncMP 服务路径不同。官方 vLLM 的 PagedAttention 原理不能自动证明某个 Windows 特性在本次启用，启动日志中的禁用项也保留。

## 失败与证据范围

- `api-probe-v1` 的第一次实际启动因 `VLLM_USE_FLASHINFER_SAMPLER=False` 被整数解析拒绝；修正为 `0` 后使用新目录重跑，原始报错保留。
- 完整资产准备、安装、下载短读与重试、pip check、版本 freeze 均有实际记录。8 项下载合同测试包含错误 Content-Range、大小/SHA 不匹配及短读重试。
- 本地原始下载块保留在运行目录中；公开证据导出仅复制文本记录和执行源码，不复制权重、安装包、运行环境或临时大文件。导出清单列出每个公开文件的源哈希与目的哈希。
- 这里的成功不能替代原规划的 **7B + 实际 SFT/DPO 适配器**服务验证；该项必须查看后续独立记录，不能把这个基座探针称为适配器部署。

来源：[官方 vLLM GPU 安装说明](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/index.html)、[固定社区构建](https://github.com/aivrar/vllm-windows-build/blob/b9bf9af514436ff7b82a721a81fb4cb966140578/docs/v0.34.0-build.md)、[官方 torch wheel 索引](https://download.pytorch.org/whl/cu130/torch/)。
