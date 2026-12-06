# 已实现测试

```powershell
python -m unittest discover -s tests -p 'test_*.py' -v
```

使用标准库 unittest；测试自行加入 src 路径，无需安装包。

- `test_sandbox.py`：严格 Schema、fixture 字段与数值、六工具业务路径、独立手算费用/库存、同 SKU 换数量、缺货/旧报价/跨订单报价、深拷贝、调用预算、故障原子性、提交后响应丢失、幂等冲突及同实例并发。
- `test_demo.py`：通过真实子进程验证默认演示、任意工作目录、拒绝覆盖输出、缺失/损坏输入，以及合法但不满足演示预期时的非零退出。

测试数量、退出码与原始输出以实际 [运行记录](../docs/experiments/README.md) 为准。它们不是模型成功率，也不覆盖持久化、多进程、真实网络延迟或安全代码隔离。
