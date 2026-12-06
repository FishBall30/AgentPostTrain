# 运行入口

当前唯一可运行入口是：

```powershell
python scripts/check_scaffold.py
```

它只检查骨架文件、JSON 模板和本地文档链接，输出 JSON 并用非零退出码报告问题。它不训练模型，不访问 API，不验证算法效果。

后续训练、数据处理、推理与评测入口在实现且验证后再加入。不要在 README 中把尚不存在的脚本描述为可运行功能。
