# 命名 LoRA 适配器的最优 checkpoint 重载检查

本记录是随机 tiny Qwen2、CPU FP32 与人工 Token 序列的工程控制，不是 7B 后训练结果或工具任务准确率。

## 实际发现

使用项目固定环境（TRL 0.24.0、Transformers 4.57.6、PEFT），为同一模型加载 `policy` 与 `reference` 两个命名 LoRA。训练配置包含 `load_best_model_at_end=True`。第一次真实运行中，验证集选中了 `checkpoint-2`，但 Trainer 尝试寻找该目录根部的 `pytorch_model.bin`；实际适配器权重位于 `checkpoint-2/policy/`。

Trainer 发出了警告并结束训练。独立重开选中适配器后，发现其参数与内存中的最后一轮模型不一致，控制检查因此失败。不能仅根据 `best_model_checkpoint` 非空，就认为内存里已经加载了最优模型。

- 失败原始记录：`runs/dpo-reference-recorded-20261211T164320032985Z/`。
- 修复后原始记录：`runs/dpo-reference-recorded-20261211T164506777575Z/`。

## 修复与实际验证

`named_lora_checkpoint.restore_named_lora` 显式加载所选目录中的 safetensors，先核对 LoRA 配置、完整参数键集合、形状、dtype 和有限性，再逐 Tensor 比较加载结果。它只恢复已有命名适配器的参数；不恢复优化器、随机状态，也不创建新适配器。

DPO Trainer 子类在 `_load_best_model` 中调用该函数。beta=0.1 与 0.2 两组都实际执行了 4 个优化器步，两组验证集均选中第 2 步而非最后第 4 步。每组 4 次梯度检查确认 reference 没有非零梯度，结束时 reference 哈希与初始相同，policy 确实变化。独立重开选中 checkpoint，以及另行保存并重开 policy 导出，参数都与内存中的选中模型完全相同。

原始 stdout/stderr 保留了进度、库弃用警告和随机模型无外部配置文件的保存提示。控制中的小型 adapter/optimizer 文件可由脚本重建；若公开导出不包含二进制文件，应保留其 SHA 清单并明确这一点。

## 面试追问

“验证集选模”和“把选中的模型真正用于推理”是两个步骤。前者确定 checkpoint 路径，后者需要可靠加载并验证身份。模型能生成文本、loss 能下降，都不足以证明载入了正确的适配器。现场可展示失败警告、两份不同的参数哈希，再打开修复后逐参数匹配的记录，说明如何防止把最后一轮误报成最优轮。

上述 CPU 检查不能保证 7B QLoRA 的显存可用；真实最长样本/偏好对仍需单独 GPU profile，最终任务效果仍需固定 heldout 评测。
