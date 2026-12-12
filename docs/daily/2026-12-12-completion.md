# 本机补全工作日志：2026-12-12

本日志按实际发生日期记录，阶段名称不代表补造十个自然日的开发历史。以下为截至16:28（UTC+8）的真实阶段结果；后续完整评价将另行补入。

## 已完成并公开

- 清洗最终主候选1640、独立源任务1624；642个L2合格候选全部完成真实BGE和本地Judge。34个业务episode最终形成24train/16validation行，包含4个原创通用训练行。原清洗只得到6行的负结果保留。
- 四个LLaMA-Factory SFT臂实际各跑两轮、六次更新；相同数据与预算，选中rank16/lr1e-4。公开TensorBoard事件、逐tensor checkpoint核对和低有效样本量限制均见[SFT报告](../experiments/completion-sft-results.md)。
- 选中SFT的N=4偏好采样完成91组/364轨迹/1666真实模型输出，得到22train/6validation对；同质组不制造输家。[偏好报告](../experiments/completion-preference-results.md)。
- DPO第一次准备路径导致大词表矩阵FP32存储开销；后续变长训练仍慢且进入共享显存。两个被停止的资源尝试原字节保留，未作为模型选择候选。修改遵循同22/6数据、2epoch、同SFT起点，新增有限资源探针与针对性CPU控制；[内存记录](../experiments/completion-memory-layout.md)明确数值非逐位等价与探针局限。
- beta0.1-v2 正式DPO于16:28:18完成：44微批、12更新、12次reference梯度检查，reference前后相同，真实导出等于best checkpoint12。偏好validation loss为0.6575378775596619；实际训练约50.49分钟，最大allocated12,025,325,056字节、reserved14,401,142,784字节。reserved不等于物理独立显存驻留。[原run](../../reports/runs/completion-dpo-beta01-v2/run.json)与[真实进程退出](../../reports/runs/completion-dpo-beta01-v2-invocation/run.json)均为completed/exit0/source unchanged，产物已推送 `8f5107a60b78c6f2a24e03d3011bf3b9ab132d35`。

## 同时完成的CPU交付工作

公开编码数据的portable重建组件在staging中经真实24/16行和7个原Arrow文件SHA核验；GPU链运行期间未修改生产源码，合并将在GPU完成后进行。

最终汇总器以现有SHA链和固定分母验证结果；未来schema控制明确是合成控制，不算模型成绩。另实际读取旧100validation，确认宽泛gzip glob会得到413行、100个task ID；三案例展示器已改为只读取完整`batch-*` cohort，并验证原生产manifest。原helper与7项CPU控制保留，尚未读取或挑选未来200test案例，选例规则仍为训练前提交的原规则。

## 当前继续工作

beta0.1 完整100validation已由冻结的隐藏监督进程自动接续。之后按原矩阵继续beta0.2、其100validation、DPO选择、小规模GRPO、四模型各200主测试/24锚点/12 no-tool，以及五框架和真实适配器吞吐。每步只有实际完成后才归档，不预填成功率，不因结果差挑选重试。

## 16:42：按用户要求暂停

用户随后明确要求保存当前成果并先暂停。已先停止等待中的最终链，再停止当前验证及上游调度树，两个supervisor真实观察直接子进程退出码1；全部已观察owned进程退出、18732无监听，实测GPU0%/0MiB。原内部run的running/unknown保持原字节。

逐文件核实47个连续terminal（46成功、1失败，仅进度），其中44个已在完整cohort、末3个仅terminal；55个raw批、220输出；索引47–50有未闭合raw。下次必须保留47个终态，先明确认证/聚合恢复合同，再恢复索引47–99共53条，不能把47条说成完整100成绩。beta0.2/GRPO/最终评测未启动。详见[暂停交接](../PAUSED_COMPLETION.md)与[完整收据](../../reports/runs/completion-user-pause-20261212-v1/pause_receipt.json)。未合入portable等staging，未发布模型。

本日志没有声称总体完成、模型普遍提高、独立显存完全驻留、强模型API已使用，或本人已经完成闭卷编码/真人模拟面试。
