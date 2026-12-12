# DPO / GRPO 的本地显存布局修复

首次真正 DPO 资源探针没有完成 Adam 预热。2026-12-12 14:20（Asia/Shanghai）受控停止前，Windows 进程计数显示 dedicated 12,501,729,280 字节、shared 2,738,880,512 字节；GPU 活跃、没有观测到 CUDA OOM，且无法从原日志得知完成了多少微批。原 child run 保留 running，外层实际终止 exit 1 和失败均保留在提交 `15cca20a82a677e122bb866a34b19b31660c6bce`。这不是丢弃低质量模型的重试：尚无正式 DPO 模型或测试成绩。

实际 PEFT 0.18.1 的 `prepare_model_for_kbit_training` 会把全部非 Params4bit 的 BF16 参数转成 FP32，包括两个巨大的词表矩阵。既有 SFT 的 LF 准备路径只将 1D norm 升 FP32。两个 `152064 × 3584` 词表矩阵的存储差额约 2.03 GiB；这是参数 payload 的算术差，不能直接当作实测 VRAM 降幅。

新 `frozen_base_preparation.py` 显式冻结整个 base，只调用 LF 0.9.5 的 norm-upcast 部分，然后使用原 Hugging Face nonreentrant checkpointing 方法和输入梯度 hook。它拒绝任意 FP32 矩阵的静默降精度，要求矩阵在加载时已经是 BF16，并验证准备前后其 storage pointer、dtype 未变。日志列出真实矩阵形状/dtype/字节与 norm dtype；`numel × element_size` 不包含量化 scale、激活、优化器或 allocator 保留空间。

BF16 矩阵和 FP32 norm 的组合也会改变残差计算精度。基础权重和所选 SFT/reference 的来源不变，不意味着旧、新策略或 reference 的 log-probability 逐位不变。DPO 目标、mask、所选预测位置、参考冻结检查、22/6 个原始偏好对、两个 beta 和各 2 epochs 不变。新 profile 使用 `lf-dpo-resource-v3` 并绑定 helper SHA，旧探针不能授权新布局训练。

GRPO 的真实 CPU 控制发现一个连带问题：在没有 autocast 的生成中，FP32 norm 输出不能直接传入 BF16 dense 矩阵。首次失败原文保留；修复在组生成、log-probability 前向及奖励续跑上明确启用配置的 BF16 autocast，分别记录实际启用状态。GC 恢复仍要求真正 nonreentrant、dropout 关闭和 hook 数不增长，不修改安装的库源码。

有限验证包括 5 个真实微型 CPU Qwen / LF 控制，以及单独 2 步、2 组、8 个实际续跑的微型 CPU GRPO 控制。独立复核还发现早期测试 fixture 的 reference 初始化 dtype 不同，已保留早期结果并修正为两条路径使用同一 FP32 adapter 字节，原容差不变。新控制比较 chosen/rejected logps、LoRA 梯度和一次 policy-only 更新前后 loss，同时验证 base/reference 不获梯度且字节不变；同权 policy/reference 的 log(2) 情况另行检查。CPU fixture 没有真实 NF4 CUDA kernel，不能证明 7B 数值逐位等价或显存能够容纳完整实验。

正式新 GPU profile 和后续训练必须另看实际记录。profile 每个微批的 forward/backward 开始与结束现在增量落盘，结束记录只在 GPU 同步完成后写出，便于区分无进度、慢执行与真正完成。

## 新 GPU 资源探针的实际结果

`reports/runs/completion-dpo-profile-v2/run.json` 已在源 `6e21a4832c44ac7316c1b6c9520d9f7b57fea90e` 上完整执行，并归档到提交 `a227dc8bde8e5747adcc968179082bddffd7227f`。真实 NF4 模型中的两个词表矩阵各占 1,089,994,752 字节，维持 BF16 原存储；57 个 norm 参数为 FP32。预热 4 微批耗时 51.50 秒；Adam 状态驻留后的最大 pair 再执行 4 微批，耗时 62.44 秒；所选 validation 形状也均完成无梯度前向。

探针实际做了 2 次训练更新，policy 发生变化，reference 的 40,370,176 个参数前后哈希不变。整个探针峰值 allocated 为 12,023,664,640 字节，reserved 为 12,731,809,792 字节。显存余量仍紧，这份有限形状探针不保证以后任意样本不会 OOM，也不能把参数 payload 的差额说成测得的全部显存降幅。探针权重被丢弃，正式两个 beta 仍从同一选定 SFT 开始。
