# 实际运行产物

本目录只保存真实运行的输出。建议每次运行单独建目录：

```text
<run_id>/
  run.json
  stdout.txt
  stderr.txt
  environment.txt
  predictions.jsonl   # 有逐样本输出时
  metrics.json        # 实际计算后才生成
```

不要复制模板中的待填字段后将状态改成 completed。运行时记录代码提交 A，结果提交 B 引用 A。不要覆盖旧失败记录。

模型、数据与视频大文件放外部或忽略目录；在记录中给出可获取位置与校验值。公开前检查输出是否含密钥、个人信息或受限数据。Git 状态干净不能证明被忽略的数据和权重未变化。

## 已归档记录

- [Day 5 正式 GPU 运行](20261210T225753216064+0800-day5/run.json)：A `466b946ade1f26bbd496d60df194062f68ebd56b`，245 项测试通过，五组模型任务各 0/12；116 次真实调用与失败全部保留。
- [Day 5 新克隆](day5-clean-clone/run.json)、[13 项独立审计](day5-evidence-audit/audit_result.json)、[完整解释及开发/下载失败索引](../../docs/experiments/20261210T225753216064+0800-day5.md)。新环境复用重新验证的本地资产；没有项目训练或 vLLM 服务。

- [20261206T105659355660+0800-scaffold](20261206T105659355660+0800-scaffold/run.json)：Day 1 骨架检查。
- [20261206T111109157701+0800-day2](20261206T111109157701+0800-day2/run.json)：Day 2 开发检查；dirty，附源文件快照。
- [20261206T111543961895+0800-day2](20261206T111543961895+0800-day2/run.json)：Day 2 开发检查；dirty，附更新后的源文件快照。
- [20261206T111656111889+0800-day2](20261206T111656111889+0800-day2/run.json)：Day 2 正式检查；干净源码提交 `eef1fcc8a1e459302af0dc254e4bac0c1af621e6`，45 项测试、4 场景与骨架检查通过。

Day 2 每个目录分别保存 tests/demo/scaffold 的 stdout、stderr，以及 run.json 和 source_manifest.json。完整解释见 [实验记录](../../docs/experiments/20261206T111656111889+0800-day2.md)。

## Day 3

- [20261206T123238363061+0800-day3](20261206T123238363061+0800-day3/run.json)：首轮开发运行，含源码快照与实际输出，93 tests 和六个步骤通过；14 个数据/评价产物独立重建一致。

Day 3 的 dataset 目录保留全部原创任务、public/private 分离文件、原始候选、预声明对照、清洗决策与两种脚本策略逐任务结果；没有真实客户数据或模型生成轨迹。private 表示评测器输入权限，不表示隐私数据。

- [20261206T123429164852+0800-day3](20261206T123429164852+0800-day3/run.json)：正式干净运行，93 tests、六个阶段通过，14产物独立重建一致。
- [day3-clean-clone](day3-clean-clone/verification.json)：重新克隆公开A，93 tests、回归、流水线和eval通过，14产物哈希匹配。
- [day3-evidence-audit](day3-evidence-audit/audit_result.json)：21 项独立证据复核通过，未调用项目回放/清洗/评测模块，直接核对哈希并从逐例记录重算指标。
- [day3-delivery-check](day3-delivery-check/run.json)：21 个可执行输入文件与 A 一致，91 个文档链接和骨架检查通过。
