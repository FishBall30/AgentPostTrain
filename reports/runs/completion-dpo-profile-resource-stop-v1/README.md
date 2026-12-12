# DPO 资源探针受控停止：原始负结果

2026-12-12 14:20（Asia/Shanghai）前后，仅终止 recorder 已记录的 launcher PID 41244 及已验证的子进程 PID 23408；原始 profile、stdout/stderr、参数和数据没有改写。外层 recorder、顺序调度器和 detached supervisor 实际收到 exit 1，并保留 failed。子进程来不及关闭的 `run.json` 仍是 running；不能把它改写成完成，也不能把未知 microbatch 数说成 0。

停止前，最大 pair 的四微批 Adam 预热尚无一个完整 case 的结束记录。Windows GPU process counters 实测 dedicated 12,501,729,280 字节、shared 2,738,880,512 字节；这是共享 GPU 内存占用的直接观察，不是观测到 CUDA OOM，也不单独证明所有耗时来自分页。模型进程仍消耗 CPU/GPU，未宣称死锁。

源码诊断发现，PEFT 0.18.1 `prepare_model_for_kbit_training` 将所有非 Params4bit 的 BF16 参数转成 FP32，包括大型词表 embedding 与 lm_head；既有 SFT 的 LF 路径只将 1D norm 升 FP32。后续将保留冻结 base 的原 BF16 二维矩阵存储、保留 FP32 norm 与 loss，使用相同选定 SFT/reference 和原始数据/训练预算。此精度准备变更须另做控制与真实新 profile，不能称旧/新浮点输出逐位等价。

本目录保存停止前实际 run 字节快照、进程父子关系、GPU/CPU 观察、拥有 PID 限定的停止脚本与 taskkill 原始输出。原完整偏好采样已成功并独立提交，不需要重新生成。
