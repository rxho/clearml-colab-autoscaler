# clearml-colab-autoscaler

**Use Google Colab Pro+ GPUs and TPUs as an on-demand ClearML compute pool. Free local GPUs take tasks first; Colab scales in only when queues back up.**

`clearml-colab-autoscaler` is a ClearML `CloudDriver` plugin plus a sidecar. The sidecar watches your ClearML queues and scales a capped pool of Colab runtimes on demand. It allocates with `google-colab-cli`, lets resident workers take tasks first, and never stops a Colab session it did not create.

[Get started in 5 minutes](getting-started/quickstart.md){ .md-button .md-button--primary }
[Configuration reference](reference/configuration.md){ .md-button }

## Architecture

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

The scaler on the LAN dials `http://apiserver:8008`. Colab VMs are on the public internet, so every bootstrapped VM receives `worker_api_server`, `worker_web_server`, and `worker_files_server` instead of those LAN names.

## What you get

![Pool Monitor Telemetry](assets/monitor-dashboard.svg)

| Capability | Where to read |
| --- | --- |
| Multi-account Colab pool with `highest_balance`, `priority`, or `round_robin` selection and 412/503 failover | [Multi-account](guides/multi-account.md) |
| Native Colab TPU v5e / v6e queues, strictly isolated from GPU queues | [TPU](guides/tpu.md) |
| Acquire-first `T4` to `L4` upgrade with no `tasks.reset` | [Lossless GPU upgrade](guides/gpu-upgrade.md) |
| Two-call dataset hydration with a zero-dup cache | [Datasets](guides/datasets.md) |
| ClearML monitor task, Prometheus `/metrics`, `/healthz`, chat webhooks | [Monitoring and alerts](guides/observability.md) |
| Rotating Jupyter keepalive, ghost-worker recovery, per-lineage recovery cap | [Architecture](architecture.md) |
| `auth login`, `init-queues`, `doctor`, `status` | [CLI reference](reference/cli.md) |

## Feature matrix

| Capability | Manual Colab notebooks | Official ClearML cloud autoscaler | `clearml-colab-autoscaler` |
| --- | --- | --- | --- |
| Multi-account Colab failover | Manual | No | Yes |
| Native Colab TPU v5e / v6e isolation | Manual | No | Yes |
| Rotating Jupyter keepalive | Manual | No | Yes |
| Lossless T4 to mid-tier live upgrade | No | No | Yes |
| Queue-overlap zero-dup dataset hydration | No | No | Yes |
| Ghost-worker and artifact-preserving orphan recovery | No | No | Yes |
| Zero-`gcloud` `auth login`, `doctor`, `status` | n/a | n/a | Yes |
| ClearML monitor, Prometheus `/metrics`, webhooks | No | Partial | Yes |

## Quick links

- [Quickstart](getting-started/quickstart.md)
- [Configuration reference](reference/configuration.md): every YAML key, its default, and its `COLAB_SCALER_*` override
- [CLI reference](reference/cli.md)
- [Troubleshooting](reference/troubleshooting.md)
- [Architecture](architecture.md)
- [Examples](https://github.com/rxho/clearml-colab-autoscaler/tree/main/examples)

## Compliance and disclaimer

You bring your own Google Colab Pro or Pro+ subscription and your own `google-colab-cli` installation, and you are responsible for complying with Google Colab's Terms of Service. `clearml-colab-autoscaler` is an independent, MIT-licensed community project, not affiliated with or endorsed by Google or ClearML.
