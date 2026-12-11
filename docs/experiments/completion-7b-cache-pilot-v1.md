# 显式缓存与连续补位 train pilot

代码 A `a1a2c618a12f927cb86c296cf0705a0cb0fcc872`，真实 UTC+08 时间 2026-12-12 01:10:52–01:14:21。[原始记录](../../reports/runs/completion-7b-cache-pilot-v1/run.json)完成退出 0；源码与外部服务五文件在运行期间均未变。[352 文件 Git blob 检查](../../reports/runs/completion-7b-cache-pilot-v1/source_git_blob_check.json)逐字节一致，没有归一化换行冒充 byte equality。

Qwen2.5-7B-Instruct、NF4/BF16、temperature=0、256 新 token、full memory，首次显式开启 prefix caching；四个独立 episode 连续补位。服务启动等待 69.766916 秒；13 批真实生成累计 100.593288 秒。成功 **6/13**，真实输出 47 次、实际工具调用 32 次；全动作结构 **46/47**，工具候选 schema **34/34**，参数无来源 **2/34**，业务里程碑 **31/43**。全部失败保留；不混入最终 test。

这与此前 pilot 的总体成功数相同，但不据此推出模型或记忆机制等价。新版本同时改动调度、缓存与中途改口的指代表达，不把两次耗时差全部归因于缓存。正式 teacher 会使用预先冻结的 temperature=0.7；性能和接受率仍以实际完整采样为准。

完成所有子任务后，归档器只清理自己创建的 server PID。Windows 强制结束服务器进程记录为退出码 1，是有记录的终止操作，并非把模型失败改为成功；模型采样子进程退出 0。清理后实查显存 1 MiB、GPU 利用率 0%。
