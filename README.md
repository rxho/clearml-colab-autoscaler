# clearml-colab-autoscaler

[![CI](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml/badge.svg)](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml)
[![Release](https://img.shields.io/github/v/release/rxho/clearml-colab-autoscaler)](https://github.com/rxho/clearml-colab-autoscaler/releases)
[![GHCR Image](https://img.shields.io/badge/ghcr.io-multi--arch-blue?logo=docker)](https://github.com/rxho/clearml-colab-autoscaler/pkgs/container/clearml-colab-autoscaler)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![Typing](https://img.shields.io/badge/typing-mypy%20%7C%20PEP%20561-brightgreen)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/rxho/clearml-colab-autoscaler)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-526CFE?logo=materialformkdocs&logoColor=white)](https://rxho.github.io/clearml-colab-autoscaler/)

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

**Use Google Colab Pro+ GPUs and TPUs as an on-demand ClearML compute pool. Free local GPUs take tasks first; Colab scales in only when queues back up.**

`clearml-colab-autoscaler` watches your ClearML queues and scales a capped pool of Colab runtimes on demand. It is a ClearML [`CloudDriver`](https://github.com/clearml/clearml) plugin plus a sidecar that allocates through [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) (`colab --auth=adc`), lets your free local workers take tasks first, and never stops a Colab session it did not create.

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

The scaler on the LAN talks to `http://apiserver:8008`. Colab VMs are on the public internet, so each bootstrapped VM receives `worker_api_server`, `worker_web_server`, and `worker_files_server` instead of those LAN names.

## Why `clearml-colab-autoscaler`?

| Capability | Manual Colab notebooks | Official ClearML cloud autoscaler | `clearml-colab-autoscaler` |
| --- | --- | --- | --- |
| Multi-account Colab failover | Manual | No | **Yes**: `highest_balance`, `priority`, `round_robin` |
| Native Colab TPU v5e / v6e isolation | Manual | No | **Yes**: `tpu-p0` / `tpu-p1` lanes, GPU and TPU families never share a queue |
| Rotating Jupyter keepalive | Manual | No | **Yes**: rotating kernel heartbeat |
| Lossless T4 to mid-tier live upgrade (no `tasks.reset`) | No | No | **Yes**: acquire first, clone, cut over |
| Queue-overlap zero-dup dataset hydration | No | No | **Yes**: `clearml-colab-prefetch` |
| Ghost-worker and artifact-preserving orphan recovery | No | No | **Yes**: clone with `org_pip`, capped per lineage |
| Zero-`gcloud` `auth login` + `doctor` / `status` | n/a | n/a | **Yes**: built in |
| ClearML monitor + Prometheus `/metrics` + webhooks | No | Partial | **Yes**: all three |

## Quickstart in 5 minutes

### 1. Mint ADC credentials without `gcloud`

```bash
uv tool install "clearml-colab-autoscaler @ git+https://github.com/rxho/clearml-colab-autoscaler.git"
clearml-colab-autoscaler auth login --out ./config/gcloud/primary.json
```

Repeat with a different `--out` for each Google account. The OAuth client is read from your `google-colab-cli` installation; nothing is embedded in this repo.

### 2. Copy and edit `config.example.yaml`

```bash
cp config.example.yaml ./config/config.yaml
```

```yaml
clearml:
  api_server: http://apiserver:8008        # LAN: what the scaler dials
  files_server: http://fileserver:8081
  worker_api_server: https://clearml-api.example.com     # Public: what Colab VMs dial
  worker_web_server: https://clearml.example.com
  worker_files_server: https://clearml-files.example.com
  access_key: ""                            # fill in outside git
  secret_key: ""
colab:
  accounts:
    - name: primary
      credentials_file: /etc/colab/primary.json
pools:
  - name: main                   # one queue; L4 first, T4 when Colab offers no L4
    queues: [main]
    tiers: [L4, T4]
scaler:
  metrics_port: 9108             # Docker image default: /healthz on 127.0.0.1:9108
```

A pool binds queues to the Colab tiers they may request. This one-pool file is the
whole setup for a single queue; `config.example.yaml` shows the full four-pool
layout with a TPU lane.

### 3. Create queues and run the pre-flight check

```bash
clearml-colab-autoscaler init-queues --config ./config/config.yaml
clearml-colab-autoscaler doctor --config ./config/config.yaml
```

### 4. Start the sidecar and inspect

Paste the `colab-autoscaler` service from `deploy/compose.colab-scaler.yaml` into your ClearML `compose.yaml` first, or use the reference stack under `examples/docker-compose-stack/`.

```bash
docker compose up -d colab-autoscaler
clearml-colab-autoscaler status --config ./config/config.yaml
```

![CLI doctor and status](docs/assets/cli-quickstart.svg)

![Pool Monitor Telemetry](docs/assets/monitor-dashboard.svg)

## Key capabilities

### Two-call dataset hydration

```python
from clearml_colab_autoscaler import declare_datasets, ensure_datasets

declare_datasets(
    task, {"corpus": {"url": "https://storage.example.com/corpus.tar.gz"}}
)  # task setup
mounts = ensure_datasets(task)  # runtime: {"corpus": "/data/corpus"}
```

Guide: [Datasets](https://rxho.github.io/clearml-colab-autoscaler/guides/datasets/).

### Three-line lossless GPU upgrade

```python
from clearml_colab_autoscaler import MigrationHelper

with MigrationHelper(task) as migration:  # registers the abort callback
    checkpoint, generation = migration.load_parent_checkpoint()
    migration.upload_checkpoint("ckpt/latest.pt")  # final upload releases the agent
```

Guide: [GPU upgrade](https://rxho.github.io/clearml-colab-autoscaler/guides/gpu-upgrade/).

### Multi-account pool

```yaml
colab:
  accounts:
    - name: primary
      credentials_file: /etc/colab/primary.json
      tier_limits: {L4: 2}
    - name: secondary
      credentials_file: /etc/colab/secondary.json
      max_tpu: 1
scaler:
  account_selection_policy: highest_balance   # or priority, round_robin
  min_cu_balance: 50
```

Guide: [Multi-account pool](https://rxho.github.io/clearml-colab-autoscaler/guides/multi-account/).

### GPU and TPU pools

```yaml
pools:                           # served in this order; one accelerator family each
  - name: gpu-high
    queues: [gpu-high-p0, gpu-high-p1]
    tiers: [G4, A100, H100]
    min_cu_balance: 100          # the expensive tiers wait below 100 CU
  - name: gpu-low
    queues: [gpu-low-p0, gpu-low-p1]
    tiers: [L4, T4]
    max_workers: 2               # per-pool cap, below the global max_workers
  - name: tpu
    queues: [tpu-p0, tpu-p1]
    tiers: [V5E1]                # or [V6E1]
colab:
  tier_limits: {L4: 2}           # per account, over every active session
  max_account_tpu: 1
```

Guide: [TPU](https://rxho.github.io/clearml-colab-autoscaler/guides/tpu/).

### Observability

```yaml
scaler:
  metrics_port: 9108             # binds 127.0.0.1; the Docker image enables this by default
  webhook_url: ""          # a credential; redacted from every log line
  webhook_format: slack    # generic, slack, discord, feishu
```

Guide: [Observability](https://rxho.github.io/clearml-colab-autoscaler/guides/observability/).

## Documentation and examples

The docs site is also available in [Simplified Chinese](https://rxho.github.io/clearml-colab-autoscaler/zh/).

| Document | Contents |
| --- | --- |
| [Docs home](https://rxho.github.io/clearml-colab-autoscaler/) | Overview, architecture, feature matrix |
| [Quickstart](https://rxho.github.io/clearml-colab-autoscaler/getting-started/quickstart/) | Prerequisites, public worker URLs, Compose sidecar |
| [Multi-account](https://rxho.github.io/clearml-colab-autoscaler/guides/multi-account/) | Account pools, selection policies, failover |
| [TPU](https://rxho.github.io/clearml-colab-autoscaler/guides/tpu/) | `V5E1` / `V6E1` queues and TorchTPU field notes |
| [GPU upgrade](https://rxho.github.io/clearml-colab-autoscaler/guides/gpu-upgrade/) | Acquire-first `MigrationHelper` upgrade |
| [Datasets](https://rxho.github.io/clearml-colab-autoscaler/guides/datasets/) | `declare_datasets` + `ensure_datasets` |
| [Observability](https://rxho.github.io/clearml-colab-autoscaler/guides/observability/) | Monitor, `/metrics`, webhooks |
| [Configuration reference](https://rxho.github.io/clearml-colab-autoscaler/reference/configuration/) | Every YAML field and env override |
| [CLI reference](https://rxho.github.io/clearml-colab-autoscaler/reference/cli/) | `clearml-colab-autoscaler` and `clearml-colab-prefetch` |
| [Troubleshooting](https://rxho.github.io/clearml-colab-autoscaler/reference/troubleshooting/) | 412, 503, TPU timeouts, ghost workers |
| [Architecture](https://rxho.github.io/clearml-colab-autoscaler/architecture/) | Topology, one tick, safety invariants, module layout |

| Example | Shows |
| --- | --- |
| [`examples/quickstart_gpu`](examples/quickstart_gpu/) | `submit.py` + `train.py` with datasets, migration, checkpoints |
| [`examples/tpu_v5e_torch`](examples/tpu_v5e_torch/) | In-process native TorchTPU training on `tpu-p1` |
| [`examples/cloud_driver_plugin`](examples/cloud_driver_plugin/) | `ColabDriver.from_scaler_config(...)` inside ClearML |
| [`examples/docker-compose-stack`](examples/docker-compose-stack/) | Sidecar, Prometheus, multi-account config, Cloudflare Tunnel |

## Development

```bash
CUDA_VISIBLE_DEVICES='' uv sync --group docs
CUDA_VISIBLE_DEVICES='' uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy src
CUDA_VISIBLE_DEVICES='' uv run pytest --cov=clearml_colab_autoscaler --cov-fail-under=85
uv run --group docs mkdocs build --strict
```

The unit tests mock `colab` and the ClearML API; they never create or stop a live session. See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CHANGELOG.md](CHANGELOG.md). Releases are cut from `v*` tags; the image is published to `ghcr.io/rxho/clearml-colab-autoscaler`.

## Compliance and disclaimer

You bring your own Google Colab Pro or Pro+ subscription and your own `google-colab-cli` installation, and you are responsible for complying with Google Colab's Terms of Service. `clearml-colab-autoscaler` is an independent, MIT-licensed community project, not affiliated with or endorsed by Google or ClearML.

## License

[MIT](LICENSE)
