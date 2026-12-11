# 三项目共同底座：原总计划 Day 1-2

这是可运行、可检查的参考实现，由 AI 辅助编写。它补齐原十天规划的公共编码材料，**不代表用户已经闭卷默写，也不代替三个项目的真实模型实验**。Python、NumPy、PyTorch 来自调用者已有的隔离环境，不在运行时下载依赖、访问网络或自动使用 GPU。

## 运行与证据

把本目录放在任意父目录下，使用已有 NumPy/PyTorch 环境运行：

```powershell
<python.exe> <common_practice目录>/record.py --output <尚不存在的日志目录>
```

已有可用 CUDA 环境时，加 `--include-cuda` 还会真实执行 CUDA FP32 与 FP16 AMP；不可用会记录失败，不自动改成 CPU。使用者需自行协调 GPU，记录器不并发抢占训练设备。

输出目录不能位于源码包内。记录器执行测试、FP32 训练和 CPU BF16 autocast 训练，保存原始 stdout/stderr、退出码、UTC 时间、环境、逐步耗时、源码快照及每个产物哈希。v3 为 28 项测试；增加手写双向链表 LRU 后为 30 项。若在 Git 仓库内调用，还记录实际 HEAD 和启动时工作区状态；在独立开发目录中 SHA 为 null，不能将开发日志称为干净提交上的正式实验。失败不覆盖，重跑使用新目录。

训练数据是三个独立固定 seed 生成的原创解析分类例：train 513、validation 128、test 128；不属于 MovieLens、Agent 轨迹或机器人数据。只按 validation loss 选择 checkpoint，再评一次 test。公开时可保留日志、指标与 checkpoint hash；`best.pt` 应存放于项目 ignored 产物目录。生成了 checkpoint 不代表完成 Qwen 微调。

## 1. 数值与损失

[numerical.py](numerical.py) 实现 Softmax、交叉熵、精确 AUC、InfoNCE、K-Means 和解码采样。

- Softmax 先减最大值。公共偏移不改变概率，指数不会上溢；极端负差可以下溢到 0。交叉熵直接用 log-sum-exp，不先把很小概率截断再取 log。真实损失超过 float64 范围时明确拒绝。
- AUC 是随机正例分数高于负例的概率，平分计 0.5。排序后使用平均秩处理并列，复杂度 O(n log n)；只有一个类别时结果为 null，不填 0。测试另用 O(PN) 成对定义复算。
- InfoNCE 假设第 i 个 query 与第 i 个 key 为正配对，归一化后除以温度，其他列作批内负例。正例排列或 false negative 不会由这个损失自动解决；小温度会加强区分，也可能加大梯度与噪声影响。
- Lloyd K-Means 在分配和均值更新之间迭代。达到位移容差不证明全局最优；空簇保留旧中心并报告，不能声称实际得到 k 个非空类别。平方距离溢出会失败。
- 采样按 temperature、Top-k、Top-p 顺序处理，保留首次使累积概率跨过 p 的 token。相同 logits 按 token index 打破平分；随机生成器由调用者传入，避免隐藏种子。`temperature=0` 不冒充合法采样温度，要贪心时使用 `top_k=1`。

## 2. Attention、归一化与低秩更新

[neural.py](neural.py) 使用可读张量运算实现 attention 与投影层，未借用 PyTorch 的 attention 函数作为生产实现；测试使用官方实现交叉核对。

注意力权重为 `softmax(QKᵀ/sqrt(d_k) + mask)`。方差缩放的推导依赖零均值、分量独立及相应方差假设，不能说任意训练状态下方差恰为 1。布尔 mask 的 True 表示允许访问；全被遮挡的行返回零，避免 `softmax([-inf,...])` 产生 NaN。这里的 causal mask 是左上三角约定，不实现 KV-cache 的位置偏移。

GQA 为若干 Q 头共享一个 K/V 头；`kv_heads=query_heads` 为 MHA，`kv_heads=1` 为 MQA。共享降低 KV 缓存体积，但本教学实现显式重复 K/V，**没有优化实际缓存占用或吞吐**。缓存理论字节数是 `2 × batch × length × layers × kv_heads × head_dim × bytes_per_element`，还须另外计算权重、激活、分配器与服务开销。

RMSNorm 对最后一维除以 `sqrt(mean(x²)+eps)` 后乘可学习权重；它不减均值。Pre-Norm 为残差梯度提供直接路径，但不保证无需 warmup 或永不梯度爆炸。LoRA 使用 `W0 + alpha/r × BA`，冻结 W0、随机初始化 A、将 B 初始化为 0。初始旁路为 0；第一步 A 梯度为 0 而 B 可更新，之后 A 才获得梯度。若两矩阵都为 0 会停在零梯度。测试验证初始等价、梯度流和合并权重等价，未宣称某个 rank 对所有任务最好。

## 3. 一次正确的训练更新

[train.py](train.py) 的执行顺序是：Dataset → DataLoader → autocast 前向 → CE → 梯度累积 → unscale → clip → optimizer step → 更新学习率进度 → validation 选模 → 最后一次 test。

本例的 batch size=31、每次最多累积 3 个 microbatch，513 不能被有效 batch size 整除。最后一组必须按**实际样本总数**归一化，而非一律除以 3。测试将大小为 2、4、1 的 microbatch 累积梯度与一次完整 batch 梯度比较；模型没有 BatchNorm/Dropout 等会改变跨 microbatch 等价性的操作。

AdamW 将权重衰减与自适应梯度更新分开；不等同于把 L2 项加入 Adam 的梯度。Warmup 按真实 optimizer update 计数，随后 cosine decay；学习率的末次更新可为 0，这不代表损失必须单调。CUDA FP16 分支使用 GradScaler，CPU BF16 不启用缩放器。前几次 CPU 运行不能证明 CUDA 分支；后来 development-v5-cuda 在独立已有 torch 2.11.0+cu128 环境上实际完成 CUDA FP32 与 FP16 AMP，均为 48 次更新、0 次跳过，AMP 的真实 logits 为 torch.float16。该记录含 30 项测试及四次训练，退出码全为 0；这验证小型训练循环，不是 7B 微调的资源证明。

本机首次运行中，oneDNN 对 `avx2_vnni_2` 的 BF16 backward 抛错。失败保留为 development-v1；v2 显式关闭 CPU AMP 的 oneDNN 优化路径，使用原生算子，实际 logits dtype 为 bfloat16，完成 48 次更新。v2 的测试还记录了 tensor 转 scalar 和 oneDNN flags 的两条警告；后续测试以 detach 读取统计、仅保存和恢复 enabled 标志，避免隐式影响。没有删除失败验证或将 FP32 伪装成 BF16。

## 4. 十道基础题与复杂度

[algorithms.py](algorithms.py) 提供原总 Day1-2 的十道题。链表操作约定输入满足文档前提；合并要求两个有序、无环、互不共享节点的链表。

| 题目 | 关键不变量 | 时间 / 额外空间 |
| --- | --- | --- |
| 反转链表 | previous 是已反转前缀，head 是未处理后缀 | O(n) / O(1) |
| 环入口 | 快慢指针相遇后，从头与相遇点同速前进 | O(n) / O(1) |
| 合并有序链表 | tail 前的结果始终有序 | O(n+m) / O(1) |
| LRU | 读取与更新均刷新最近使用位置 | 平均 O(1) / O(capacity) |
| 最长无重复子串 | 左边界只向右移动 | O(n) / O(字符数) |
| 第 K 大 | 小根堆或三路 quickselect | 堆 O(n log k)；快选平均 O(n)、最坏 O(n²) |
| 前 K 高频 | 频次降序、数值升序平分规则 | O(n+u log k) / O(u) |
| 接雨水 | 较低一侧的已知最高边界决定可结算水量 | O(n) / O(1) |
| 三数之和 | 排序、定一位、双指针并去重 | O(n²) / 排序副本 O(n) |
| 合并区间 | 结果区间有序且互不相交，端点接触可合并 | O(n log n) / O(n) |

LRU 提供两种实现：`LRUCache` 使用 OrderedDict；`LinkedLRUCache` 手写双向链表、头尾哨兵与 dict 索引，每次 get/put 将节点移动到尾部，满容量时淘汰头部的真实节点。测试用独立普通 list 参考实现比较 6 个容量各 500 次随机操作，并核对前后指针和索引一致性。dict 的查找复杂度是平均 O(1)，不声称任意恶意哈希冲突下都为常数。快选保留输入副本，实际额外空间 O(n)，不是原地版本。排序内部空间按 Python 实现计算。

## 5. 用户练习验收

先关掉参考实现，说明输入、边界和复杂度，再独立编码。至少构造正常、空/单元素、重复/并列与异常输入四类案例。再打开测试核对，并口述失败原因。`user_unaided_practice_performed=false` 只由真实练习记录更新，运行参考测试不能自动将它改为 true。

面试追问示例：为什么最后一组累积不能固定除以累积步数？为什么全 masked 行不能直接 softmax？为什么 AUC 的 ties 要平均秩？为什么 LoRA A 在第一步没有梯度？为什么手写 GQA 并不代表已经节省推理显存？为什么通过全部测试仍不能宣称某模型有业务收益？

## 官方资料核验

2026-12-11 核对 PyTorch 2.14 文档中相应公式和 API 段落；实现仍以实际环境测试为准：

- [AMP 梯度累积与 unscale/clip 顺序](https://docs.pytorch.org/docs/2.14/notes/amp_examples.html)
- [SDPA 的 mask、causal 与 GQA 语义](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [AdamW 的解耦衰减](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html)
- [交叉熵的 reduction 与 log-softmax 关系](https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html)

这些页面支持 API 与数学定义，不支持本项目训练效果、跨硬件一致性或用户个人熟练度。
