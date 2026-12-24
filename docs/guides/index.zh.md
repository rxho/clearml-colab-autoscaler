# 使用指南

每项能力一个页面。各页内容与源码保持一致；配置键链接到[配置参考](../reference/configuration.md)。

| 指南 | 能力 |
| --- | --- |
| [多账号算力池](multi-account.md) | 多个 Google 账号组成一个池、选择策略、上限、故障转移 |
| [原生 TPU](tpu.md) | `V5E1` / `V6E1` 队列与 TorchTPU 用法 |
| [GPU 无损升配](gpu-upgrade.md) | 借助 `MigrationHelper` 先获取再升级的 `T4` 到 `L4` 升级 |
| [数据集缓存](datasets.md) | `declare_datasets` + `ensure_datasets`、预取、不重复下载的复用 |
| [监控与告警](observability.md) | 监控任务、`/healthz`、`/metrics`、webhook |
