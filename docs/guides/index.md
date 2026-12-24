# Guides

One page per capability. Each page follows the source code; config keys link to the [Configuration reference](../reference/configuration.md).

| Guide | Capability |
| --- | --- |
| [Multi-account pool](multi-account.md) | Several Google accounts in one pool, selection policies, caps, failover |
| [Native TPU](tpu.md) | `V5E1` / `V6E1` queues and TorchTPU field notes |
| [Lossless GPU upgrade](gpu-upgrade.md) | Acquire-first `T4` to `L4` upgrade with `MigrationHelper` |
| [Datasets](datasets.md) | `declare_datasets` + `ensure_datasets`, prefetch, zero-dup reuse |
| [Monitoring and alerts](observability.md) | Monitor task, `/healthz`, `/metrics`, webhooks |
