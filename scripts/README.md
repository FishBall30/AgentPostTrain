# 运行入口

在仓库根目录，Python 3.11+（本次实际验证 3.14.6）与 Git 即可运行；仅标准库，无需模型或 API。

| 命令 | 实际用途 |
| --- | --- |
| `python scripts/check_scaffold.py` | 骨架、模板、文档链接和忽略规则 |
| `python scripts/show_tools.py` | 导出六个工具的真实 Schema |
| `python scripts/demo_sandbox.py` | 四个脚本驱动的合成场景及完整 trace |
| `python -m unittest discover -s tests -p 'test_*.py' -v` | 业务契约与 CLI 测试 |
| `python scripts/record_run.py` | 干净源码版本上的 tests/demo/scaffold 归档 |

`demo_sandbox.py --output <新文件路径>` 拒绝覆盖已有文件；`--fixture` 可指定严格合法的合成状态。演示断言针对默认样例，更换状态可能合理地导致检查不通过。

`record_run.py --allow-dirty` 明确保存开发期状态和输入快照；普通正式记录要求先提交代码。`--timeout 120` 为每个检查进程的时间上限，不是模拟器工具的网络超时设置。原始输出由子进程真实生成，失败与非零退出码不被覆盖。

尚无训练入口。不要把上述命令描述成模型训练或泛化评测。
