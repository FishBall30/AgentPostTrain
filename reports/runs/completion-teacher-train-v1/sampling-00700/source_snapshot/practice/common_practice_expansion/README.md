# 共同手写练习补充：缓存、图文损失、图像分块和恢复训练

本目录补齐原文明确列出的共同基础练习，不扩展 OmniTune 或其他项目的训练任务。来源是 `wuyin_docs/01_岗位宣传与求职自荐书.md` 第 182–183 行，以及 `03_面试预测题库与标准答案.md` 第 511–530 行。实现由 AI 辅助完成；参考代码与测试通过不代表用户已能闭卷编写、讲解或通过真实面试。

2026-12-12 00:49:30–00:49:51（UTC+08:00）已实际运行 [归档记录](runs/validation-v1/run.json)：23 个测试、连续训练、停止训练、新进程恢复训练共 4 个步骤，退出码全部为 0；Python 3.14.6、PyTorch 2.15.0+cpu、Windows、单线程 CPU。复用 RoleRec 已有环境，没有安装依赖、占用 GPU 或修改三个项目的源文件。测试原始输出见 [tests.stderr.txt](runs/validation-v1/tests.stderr.txt)。

| 练习 | 实现 | 独立对照与范围 |
|---|---|---|
| GQA + KV 单步 | [neural.py](neural.py) 的 `gqa_step` | 逐步输出和 Q/K/V 梯度对照 PyTorch 完整 causal SDPA；包括 MHA/MQA 两个极端 |
| SigLIP 损失 | `siglip_loss` | 二样本手算、独立 BCE-with-logits 值与梯度、联合重排不变性、极值和非法输入 |
| ViT Patch Embedding | `PatchEmbedding` | 独立 Conv2d 值与梯度、4×4 手算块顺序；没有训练完整 ViT |
| 断点续训 | [resume_training.py](resume_training.py) | 真实 AdamW + dropout；三个独立进程比较完整状态，不只加载权重 |

## 运行与文件

在此目录运行，输出必须是不存在的新目录：

```powershell
$py = 'D:\learning\interview_prep\projects\RoleRec-LLM\.venv\Scripts\python.exe'
& $py record.py --output runs\my-new-run
```

复制到其他仓库时，选择安装了相同 PyTorch 的 Python 解释器。脚本根据自身路径定位文件，不依赖原仓库代码。`record.py` 保存命令、真实时间、stdout/stderr、退出码、源码快照和逐产物 SHA256。检查点只含张量和基础数据结构，用 `weights_only=True` 读取；它是本地可信运行产物，不是通用不可信模型文件扫描器。

也可分步运行：

```powershell
& $py -m unittest discover -s tests -v
& $py resume_training.py --output runs\continuous-new
& $py resume_training.py --output runs\stopped-new --stop-step 7
& $py resume_training.py --output runs\resumed-new --resume runs\stopped-new\checkpoint.pt
```

## GQA：先画形状，再解释因果关系

输入为 $Q\in\mathbb R^{B\times H_q\times1\times D}$，新增 K/V 为 $B\times H_{kv}\times1\times D$，要求 $H_q$ 能整除为 $H_{kv}$ 个组。历史缓存一直按 $H_{kv}$ 保存，计算时才按组扩展到 $H_q$。每步结果为 $\operatorname{softmax}(QK^\top/\sqrt D)V$。这与 [GQA 原文 §2.2](https://arxiv.org/html/2305.13245v3#S2.SS2) 的分组共享定义一致；这里没有复现论文的 checkpoint 转换和继续预训练实验。

缓存只包含过去与当前 token，因此单步 `[1,T]` 可见所有缓存位置。若机械地套左上对齐三角 mask，就会只看到最左侧位置；测试通过与完整序列的 causal SDPA 比较来识别这个错误。未来 token 尚未进入接口，不能通过“先写全序列 KV”再声称严格自回归。

每层 KV 存储量为 $2BTH_{kv}D$ 个元素，再乘 dtype 字节数；本实现为清楚展示而每步 `cat`，追加复制的累计成本随序列长度平方增长。它没有实现分页、RoPE、滑动窗口、padding batch 或性能优化，不能据此报告推理加速。`KVCache` 不原地修改旧缓存，但张量仍可被调用方修改，调用方须按只读约定使用。推理时可由调用方使用 `torch.inference_mode()`。

闭卷追问：`repeat` 与 `repeat_interleave` 为什么不同？为什么不把扩展后的 Hq 存回缓存？已有 cache 的多 token prefill 如何构造带位置偏移的 causal mask？最后一题是后续练习，本实现只接受单步。

## SigLIP：分母、符号与稳定计算

令 $x_i,y_j$ 是归一化图文表示，$s_{ij}=e^a x_i^\top y_j+b$，配对正例 $z_{ii}=1$，其余 $z_{ij}=-1$。这里严格采用 [SigLIP 原文 Algorithm 1、§3.2](https://arxiv.org/pdf/2303.15343) 的批内目标：

$$
L=\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}\operatorname{softplus}(-z_{ij}s_{ij}).
$$

它按 B 归一，不是对 $B^2$ 对直接求均值；没有 CLIP 的行/列 softmax 分母，也不需要把同一矩阵再转置重复算一次。实现允许 a、b 作为可求梯度标量，但本目录没有训练图文编码器。稳定 `softplus` 避免直接计算 `log(sigmoid(...))` 下溢。零向量没有归一化方向，必须拒绝；有限极大向量先缩放再求范数。

手推：两组正交单位向量、$a=b=0$ 时，两个对角 logit 为 1，两个非对角为 0，因此 $L=\log(1+e^{-1})+\log 2$。独立 BCE 测试用 0/1 标签、`sum / B`，并比较特征、a 和 b 的梯度。批内非配对并不保证语义真的不匹配，假负例仍是数据问题。

## ViT Patch：顺序必须和权重一致

H、W 必须被 patch 边长 P 整除，块数 $N=(H/P)(W/P)$。`unfold` 得到 `[B,C*P*P,N]`，转置后用线性层投影成 `[B,N,E]`。patch 按从左到右、从上到下排序；块内是 channel、row、column 顺序。若改变 flatten 顺序，必须同步改变投影权重，不能仅凭输出形状相同判断正确。

将线性权重 `[E,C*P*P]` reshape 成 `[E,C,P,P]`，就是 kernel=P、stride=P 的 Conv2d 的同一运算；测试独立检查输入、权重与 bias 梯度。来源核验范围为 [ViT 原文 §3.1 的 patch projection 和式 (1)](https://arxiv.org/html/2010.11929v2#S3.SS1)。完整 ViT 还需 class token、位置编码、Transformer 等，本模块没有实现这些部分，也没有 ImageNet 精度声明。

## 断点续训：恢复训练状态，而非只恢复模型

固定原创解析数据 37 条、batch=8，包含不足整 batch 的末批；MLP 3→12→1，Tanh、dropout=0.25、float64、AdamW，18 个更新。这里用手工采样器使每个 checkpoint 的 permutation、cursor、epoch 与 RNG 显式可查，没有 DataLoader worker 预取状态。

1. 进程 A 从相同 seed 连续更新到 18。
2. 进程 B 更新到 7，保存检查点后正常退出。
3. 新进程 C 重建模型与优化器，恢复状态，继续至 18。
4. 逐项比较模型参数、AdamW 一二阶矩与 step、随机数、样本顺序、完整 loss 轨迹与最终 logits。

检查点包含固定配置、数据 SHA256、模型、优化器、CPU RNG、独立 sampler RNG、样本排列和游标。模型初始化会消耗 RNG，所以必须在构造和加载完成后恢复 dropout 的 RNG。加载器拒绝配置/数据/版本不一致、不完整优化器、非法排列、游标/历史不一致、非有限数值和损坏文件。输出使用独占新建，不能覆盖旧证据。

实测所有 18 个比较项为真。停止在 7 步的同训练数据 BCE 为 **0.6735468832958599**；连续 18 步和恢复 18 步均为 **0.5796312263547019**。[连续 summary](runs/validation-v1/continuous/summary.json) 与 [恢复 summary](runs/validation-v1/resumed/summary.json) 的字节也一致；checkpoint 文件封装 SHA 不同，不能混淆“张量和训练状态完全一致”与“torch.save 容器字节一致”。

负对照实际运行了丢弃 AdamW 状态和故意更换 dropout RNG，两者都偏离连续训练。这说明测试能识别关键恢复错误。这是完成 optimizer step 后的受控退出与进程重启，不是写入中断电恢复；没有验证 CUDA、AMP GradScaler、分布式、跨 PyTorch 版本或跨硬件确定性。训练集上的 loss 仅说明计算和恢复行为，不证明泛化、真实任务训练收益或用户掌握程度。

## 原文核验范围与接下来本人练习

本次实际查阅 GQA §2.2、SigLIP Algorithm 1 与 §3.1–3.2、ViT §3.1；没有宣称完整精读三篇论文、复现其大规模实验或达到论文性能。上述实现、对照和测试均为独立编写的教学代码，未复制论文伪代码作为测试 oracle。

下一次本人练习应遮住实现，先写输入合同和公式，再写代码，最后用本目录测试核对；录制解释 GQA 单步 mask、SigLIP 分母、Patch 顺序和恢复时机。真实练习时间、独立完成与卡点须由本人填写，当前全部是 `human_pending`。
