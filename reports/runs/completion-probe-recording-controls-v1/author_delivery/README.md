# Probe 请求证据增量落盘（隔离实现）

这是实现作者的 CPU 自测包，不是独立审计或模型性能结果。只复制并修改 `record_probe.py`；shared `portfolio_delivery/vllm_local` 和运行中的 server 文件没有被本包改动。由 owner 审阅后合并，不能直接在此 staging 运行完整 probe（这里没有 runtime/server）。

## 改动

每次 `ask` 使用 `requests/<phase>/request-<index>` 的三个独立文件：

- `.request.json`：HTTP 前以独占创建方式预留身份，保存确切请求、phase、index。重复身份在发请求前失败，不覆盖旧尝试。
- `.response.bin`：完整读取 HTTP body 后、解析 JSON 前保存原始字节；包括 HTTPError 的错误 body。坏 JSON、无有效 usage 等失败也不删除它。
- `.receipt.json`：保存实际状态、请求、延迟、原响应 SHA/长度/路径；有效响应另存解析结果与 usage，失败记录 stage 与错误。传输尚未取得完整 body 时不伪造响应文件。

warmup 与两个并发阶段的 phase 名固定为 `warmup`、`concurrency-1`、`concurrency-4`。一次成功 probe 仍是 1 次 warmup 和 32 次正式请求，温度 0、max_tokens 64、stream false、prompt/model 名及其他 server/seed/cache/adapter 逻辑均未改。

每请求延迟在 HTTP body 完成或请求失败时截取，早于 raw 写盘和 JSON 解析；请求预留文件也在计时前。这比旧版包括 JSON 解析的 latency 口径更窄，因此新旧 latency 不应无说明混用。batch wall 仍包含预留文件、HTTP、JSON 解析、日志写盘及线程池开销，metadata 明确记录。失败批次可能取消未开始的 queued requests，最终独立统计实际 request/raw/receipt 文件数，不把 planned 16 冒充实际 16。

响应文件写入前仍有很短的进程中断窗口；本包不承诺断电持久性或获得尚未完整读出的网络 body。已关闭文件即留存，不要求整批成功才保存。现有 finally artifact SHA 清单自动包括新证据文件。

## 实际验证

命令见 `controls-v2/run.json`。8 项本地 fake HTTP 控制通过，进程 0.1703 秒，unittest 0.064 秒：

1. 原始字节在 JSON 解析前存在，latency 在写盘前截取，payload 不变。
2. 非法 JSON/编码保留原始字节和失败 receipt。
3. 无效 completion_tokens 保留原始 body。
4. HTTP 503 保留错误 body 与实际状态码。
5. 传输异常保留请求/失败 receipt，不虚构 body。
6. 成功 1+16+16 模拟请求获得 33 组独立文件，phase 不冲突。
7. 并发批次一项解析失败后，每个实际开始的 HTTP 调用都保留 body/receipt；未开始项不计入。
8. 重复身份/非法 phase 在网络前拒绝，不覆盖证据。

`controls-v1` 原失败完整保留：最初控制错误假定 `pool.map` 首项失败后全部 16 个 queued 请求仍会启动；实际会取消未开始项。第二版控制以 fake opener 记录的实际调用集合为分母，并使用 barrier 确保确有并发中的完成请求，生产脚本字节没有因该测试修正改变。

所有响应均为明确标注的模拟控制，不计入模型请求数或性能成绩；没有运行完整 server/probe，也没有测试真实模型 HTTP 集成。合并后由 owner 在既定真实 probe 中验证该接口并归档输出，不新增模型预算。
