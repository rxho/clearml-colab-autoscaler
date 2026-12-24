# clearml-colab-autoscaler

**把一个或多个 Google Colab Pro+ 账号的 GPU 和 TPU 变成一个自动化、感知成本的 ClearML 算力池，与本地免费 GPU 协同工作。**

`clearml-colab-autoscaler` 由一个 ClearML `CloudDriver` 插件和一个 sidecar 组成，后者根据 ClearML 队列的需求，在上限范围内调节 Colab 运行时池。它通过 `google-colab-cli` 分配资源，让常驻 worker 优先领取任务，并且绝不会停止不是由它创建的 Colab 会话。

[5 分钟快速开始](getting-started/quickstart.md){ .md-button .md-button--primary }
[配置参考](reference/configuration.md){ .md-button }

## 架构

```mermaid
flowchart LR
    subgraph ClearML["ClearML Server"]
        API["API server (LAN API)"]
        WEB["Web server (public HTTPS proxy)"]
        FILES["Files server (public HTTPS proxy)"]
    end
    subgraph Resident["Resident workers (zero cost)"]
        LOCAL["Local GPU workstation"]
        EXT["External L4 worker"]
    end
    subgraph Sidecar["clearml-colab-autoscaler sidecar"]
        SCALER["Pool autoscaler"]
        HZ["/healthz and /metrics"]
        HOOK["Webhook alerts"]
        KA["Rotating Jupyter keepalive"]
    end
    subgraph Colab["Multi-account Colab pool"]
        HIGH["G4 / A100 / H100"]
        MID["L4"]
        LOW["T4"]
        TPU["Native TPU v5e / v6e"]
    end
    CACHE["Queue-overlap dataset cache (R2 / S3)"]

    TASKS["Queued tasks"] --> API
    API <--> SCALER
    SCALER --> KA
    SCALER --> HZ
    SCALER --> HOOK
    KA --> Colab
    API --> LOCAL
    API --> EXT
    API --> Colab
    CACHE --> Resident
    CACHE --> Colab
    WEB -. "worker_web_server" .-> Colab
    FILES -. "worker_files_server" .-> Colab
```

局域网内的 scaler 访问 `http://apiserver:8008`。Colab VM 位于公网，因此每个完成引导的 VM 拿到的是 `worker_api_server`、`worker_web_server` 和 `worker_files_server`，而不是这些局域网主机名。

## 你能得到什么

![算力池监控遥测](assets/monitor-dashboard.svg)

| 能力 | 延伸阅读 |
| --- | --- |
| 多账号 Colab 池，支持 `highest_balance`、`priority` 或 `round_robin` 选择策略及 412/503 故障转移 | [多账号](guides/multi-account.md) |
| 原生 Colab TPU v5e / v6e 队列，与 GPU 队列严格隔离 | [TPU](guides/tpu.md) |
| 先获取再升级的 `T4` 到 `L4` 升级，不调用 `tasks.reset` | [GPU 升级](guides/gpu-upgrade.md) |
| 两次调用完成数据集装载，缓存零重复 | [数据集](guides/datasets.md) |
| ClearML 监控任务、Prometheus `/metrics`、`/healthz`、聊天 webhook | [可观测性](guides/observability.md) |
| 轮换式 Jupyter keepalive、幽灵 worker 恢复、按任务谱系限制恢复次数 | [架构](architecture.md) |
| `auth login`、`init-queues`、`doctor`、`status` | [CLI 参考](reference/cli.md) |

## 功能对比

| 能力 | 手动使用 Colab notebook | ClearML 官方云端 autoscaler | `clearml-colab-autoscaler` |
| --- | --- | --- | --- |
| 多账号 Colab 故障转移 | 手动 | 否 | 是 |
| 原生 Colab TPU v5e / v6e 隔离 | 手动 | 否 | 是 |
| 轮换式 Jupyter keepalive | 手动 | 否 | 是 |
| T4 无损在线升级到中档 GPU | 否 | 否 | 是 |
| 队列重叠时零重复的数据集装载 | 否 | 否 | 是 |
| 幽灵 worker 恢复与保留产物的孤儿恢复 | 否 | 否 | 是 |
| 零 `gcloud` 的 `auth login`、`doctor`、`status` | 不适用 | 不适用 | 是 |
| ClearML 监控、Prometheus `/metrics`、webhook | 否 | 部分 | 是 |

## 快速链接

- [快速开始](getting-started/quickstart.md)
- [配置参考](reference/configuration.md)：每个 YAML 键、默认值及其 `COLAB_SCALER_*` 覆盖项
- [CLI 参考](reference/cli.md)
- [故障排查](reference/troubleshooting.md)
- [架构](architecture.md)
- [示例](https://github.com/rxho/clearml-colab-autoscaler/tree/main/examples)

## 合规与免责声明

你需要自备 Google Colab Pro 或 Pro+ 订阅以及自己的 `google-colab-cli` 安装，并有责任遵守 Google Colab 的服务条款。`clearml-colab-autoscaler` 是一个独立的、采用 MIT 许可的社区项目，与 Google 和 ClearML 无关联，也未获其认可。
