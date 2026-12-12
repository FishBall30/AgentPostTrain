# 原创合成样例

[shop_state.json](shop_state.json) 是本项目原创的合成商店初始状态，标明 `data_origin=synthetic`。包含 3 个 SKU 与 3 个订单；金额单位为分，库存表示未分配的可用数量。订单已有数量不包括在可用库存中，未发货换货可释放旧商品数量。

它用于开发期单测与脚本演示，不是真实客户数据、训练集或独立泛化测试集。每个场景重新构造 Sandbox，互不共享状态。完整字段由 `Sandbox` 构造器严格校验，未知字段、错误类型和不合法引用均拒绝。

样例版本与校验值见 [shop_state.v1.json](../manifests/shop_state.v1.json)。不依赖外部下载。
