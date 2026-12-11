# 本机 Windows vLLM 实测

这是 **aivrar 社区 Windows 构建**的实际运行记录，不是官方 Linux 部署验收。
本机没有可用 WSL。原规划要求真实 vLLM 服务和吞吐比较，没有强制 Linux；这里披露社区 Windows 的具体实现，不能描述成官方 Linux 部署。准备过程未升级驱动、修改系统 PATH 或运行厂商安装批处理。

## 已完成的真实探针

`runs/api-probe-v2/run.json` 记录 2026-12-11 23:32:03 至 23:33:21（北京时间）的实际运行。模型为官方 `Qwen/Qwen2.5-1.5B-Instruct`，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，权重 SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`。

| 条件 | 实际请求 | 输出 token | 实测总输出吞吐 | 请求延迟中位数 | 样本最大延迟 |
|---|---:|---:|---:|---:|---:|
| 并发 1 | 16 | 1,024 | 32.4522 token/s | 1.9587 s | 2.0614 s |
| 并发 4 | 16 | 1,024 | 119.9600 token/s | 2.0388 s | 2.4382 s |

启动耗时 33.1174 秒，另有 1 次预热，不计入上表。每个请求最大输出 64 token；本次全部达到长度上限，因此这不是回答质量或任务成功率评测。使用同一服务、同一组编号提示、temperature=0、FP16、上下文 2,048、prefix caching 关闭；没有训练适配器、量化、HTTP 流式 TTFT 或 Transformers 对照。16 个样本的 nearest-rank P99 恰好等于最大值，不能据此估计生产长尾延迟。并发 4 增加的是总吞吐，不表示单个请求延迟下降。

环境：portable CPython 3.13.14、torch 2.14.0+cu130、vLLM 0.34.0、Transformers 5.22.2、triton-windows 3.8.0.post29；RTX 5070 Ti Laptop 12 GB。真实模型/源码运行前后哈希一致。服务只监听 `127.0.0.1:18731`，录制器结束时清理了自己启动的父子进程；服务不作为常驻后台程序保留。

## 复现

另一个独立真实运行 `runs/api-probe-7b-nf4-v1/run.json` 已验证官方 `Qwen2.5-7B-Instruct`（revision `a09a35458c702b33eeacc393d103063234e8bc28`）通过插件进行 NF4 双重量化加载：启动 57.1958 秒；各 16 个请求、各 1,024 输出 token，单并发 25.7551 token/s，四并发 95.1993 token/s，中位延迟分别 2.4929 / 2.6320 秒。它使用 BF16 计算、4,096 上下文、0.75 显存预算；同样是基座服务，尚无适配器。该轮的权重与 config 哈希前后一致，记录中的 `adapter_inputs_unchanged=true` 对空适配器集合成立，**不表示已经测试了适配器**。

vLLM 0.34 的 bitsandbytes 支持通过官方 `vllm-bnb-plugin` 提供，独立 `install_bnb.py` 锁定并校验了插件 0.0.3 与 bitsandbytes 0.50.2；安装和 `pip check` 均有原始记录。后续 `serve_probe.py --adapter` 实现对每个请求显式传入 `LoRARequest`，2 个 CPU 合同测试验证转发和拒绝时不回落基座；真实 GPU 适配器结果仍须后续独立日志。

## 轨迹生成专用原始 Token 接口

`serve_raw.py` 的 `/generate` 不使用社区聊天端点的文本后处理。它校验官方 7B 的全部 13 个文件，按官方模板生成 Token IDs，直接送入 vLLM，再逐个返回实际输出 ID。请求只接受 `messages / temperature / max_new_tokens / seed`；响应保留 `output_ids / prompt_ids_sha256 / raw_text / finish_reason / input_tokens / output_tokens`，以及对应的服务身份哈希。所有角色控制 Token 均保留，禁止 JSON 修补或截断上下文。输入与输出内容是否符合工具任务，由上层沙箱单独判断。

`runs/raw-api-probe-v3/run.json` 是实际 7B GPU 四并发验证：输入均为 46 Token，输出依次 18 / 24 / 17 / 22 Token，均自然停止；客户端独立重算模板 ID 哈希和原始解码，全部一致。此前 v1/v2 因 Transformers 5.22 把 `return_dict` 默认改为 `True` 导致接口拒绝，失败日志保留；服务与客户端显式指定 `return_dict=False` 后重跑成功。当前 15 项 CPU 合同测试覆盖下载、适配器转发和 HTTP 输入/超长/身份错配/超时路径，不能把这些控制测试称作模型准确率。

```powershell
& ./runtime/python.exe serve_raw.py --model <本地7B目录> --manifest <completion_qwen7b.json> --identity-output <新的identity.json路径>
```

只监听 `127.0.0.1:18732`。`GET /health` 返回模型 revision、各资产 SHA、环境、服务源码哈希及适配器身份；无适配器时 `adapter_files_sha256={}`。输入 ID 的哈希算法为整数列表的紧凑 JSON `json.dumps(ids, separators=(',',':'))` 的 UTF-8 SHA-256。采样参数显式固定 top_p=0.95、top_k=20、repetition_penalty=1.05；温度和随机种子来自各次请求。Windows vLLM 与 Transformers 即使使用同一权重和种子，也不承诺浮点运算与采样结果逐位一致；公平评测必须固定后端。

长轨迹生成可显式增加 `--enable-prefix-caching`，复用相同提示词前缀的 KV；默认仍关闭。服务身份记录实际开关并绑定源码哈希。上述已完成探针均为关闭缓存的结果，不能拿后来开启缓存的吞吐直接宣称其他变量完全相同；缓存是否加速及任务输出是否变化，以新的独立运行记录为准。

在 Windows PowerShell 中，以本目录为当前目录，已有可用 Python 执行：

```powershell
python prepare.py --stage assets
python prepare.py --stage install
& ./runtime/python.exe -m unittest test_ranges -v
& ./runtime/python.exe record_probe.py --model <已校验的本地Qwen目录> --output runs/api-probe-new
```

7B NF4 另需先运行 `runtime/python.exe install_bnb.py`，再给录制器增加 `--quantization bitsandbytes --dtype bfloat16 --memory 0.75 --context 4096`。`install_bnb.py` 的预解析报告是可审计的历史来源，已安装环境仍由实际 `pip check` 验证。

`prepare.py` 使用独立 `runtime/`，下载数 GB 文件；每次产生新的日志目录，已有输出不会覆盖。当前 CA 路径是本机 Git for Windows 的证书包，其他机器应显式配置正确的 CA。模型需要先按 AgentPostTrain 的 `data/manifests/day5_qwen.json` 获取并校验；不使用外部推理 API。模型资产及环境不纳入 Git。

`vendor/manifest.json` 固定了社区 HTTP launcher 的 commit、Git blob 和 SHA-256，原 MIT LICENSE 随源码保留。它通过单个调度任务持有同步 vLLM engine，按 request_id 分发结果；这和 Linux 的 AsyncMP 服务路径不同。官方 vLLM 的 PagedAttention 原理不能自动证明某个 Windows 特性在本次启用，启动日志中的禁用项也保留。

## 失败与证据范围

- `api-probe-v1` 的第一次实际启动因 `VLLM_USE_FLASHINFER_SAMPLER=False` 被整数解析拒绝；修正为 `0` 后使用新目录重跑，原始报错保留。
- 完整资产准备、安装、下载短读与重试、pip check、版本 freeze 均有实际记录。8 项下载合同测试包含错误 Content-Range、大小/SHA 不匹配及短读重试。
- 本地原始下载块保留在运行目录中；公开证据导出仅复制文本记录和执行源码，不复制权重、安装包、运行环境或临时大文件。导出清单列出每个公开文件的源哈希与目的哈希。
- 这里的成功不能替代原规划的 **7B + 实际 SFT/DPO 适配器**服务验证；该项必须查看后续独立记录，不能把这个基座探针称为适配器部署。

来源：[官方 vLLM GPU 安装说明](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/index.html)、[固定社区构建](https://github.com/aivrar/vllm-windows-build/blob/b9bf9af514436ff7b82a721a81fb4cb966140578/docs/v0.34.0-build.md)、[官方 torch wheel 索引](https://download.pytorch.org/whl/cu130/torch/)。
