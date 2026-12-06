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

- [20261206T105659355660+0800-scaffold](20261206T105659355660+0800-scaffold/run.json)：Day 1 骨架检查。
