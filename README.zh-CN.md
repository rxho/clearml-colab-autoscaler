# clearml-colab-autoscaler

[![CI](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml/badge.svg)](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml)
[![Release](https://img.shields.io/github/v/release/rxho/clearml-colab-autoscaler)](https://github.com/rxho/clearml-colab-autoscaler/releases)
[![GHCR Image](https://img.shields.io/badge/ghcr.io-multi--arch-blue?logo=docker)](https://github.com/rxho/clearml-colab-autoscaler/pkgs/container/clearml-colab-autoscaler)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![Typing](https://img.shields.io/badge/typing-mypy%20%7C%20PEP%20561-brightgreen)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/rxho/clearml-colab-autoscaler)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-526CFE?logo=materialformkdocs&logoColor=white)](https://rxho.github.io/clearml-colab-autoscaler/zh/)

[English](README.md) | **简体中文** | [日本語](README.ja.md)

**把 Google Colab Pro+ 的 GPU 和 TPU（单个或多个账号）变成自动化、感知成本的 ClearML 计算池，并与你的免费/本地 GPU 无缝协同工作。**

`clearml-colab-autoscaler` 由一个 ClearML [`CloudDriver`](https://github.com/clearml/clearml) 插件和一个 sidecar 组成，后者根据 ClearML 队列的需求，对一个设有上限的 Colab 运行时池进行调谐。它通过 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)（`colab --auth=adc`）分配资源，让免费的本地 worker 优先领取任务，并且绝不会触碰非它自己创建的 Colab 会话。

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

局域网内的 scaler 访问 `http://apiserver:8008`。Colab VM 位于公网，因此每台完成引导的 VM 拿到的是 `worker_api_server`、`worker_web_server` 和 `worker_files_server`，而不是这些局域网地址。

## 为什么选择 `clearml-colab-autoscaler`？

| 能力 | 手动使用 Colab notebook | ClearML 官方云 autoscaler | `clearml-colab-autoscaler` |
| --- | --- | --- | --- |
| 多账号 Colab 故障转移 | 手动 | 否 | **是**：`highest_balance`、`priority`、`round_robin` |
| 原生 Colab TPU v5e / v6e 隔离 | 手动 | 否 | **是**：`tpu-p0` / `tpu-p1` 通道，GPU 与 TPU 系列绝不共用队列 |
| 轮换式 Jupyter keepalive | 手动 | 否 | **是**：轮换 kernel 心跳 |
| T4 到中档 GPU 的无损在线升级（无需 `tasks.reset`） | 否 | 否 | **是**：先获取、再克隆、最后切换 |
| 基于队列重叠的零重复数据集预取 | 否 | 否 | **是**：`clearml-colab-prefetch` |
| 幽灵 worker 恢复且保留 artifact | 否 | 否 | **是**：携带 `org_pip` 克隆，每个谱系有上限 |
| 零 `gcloud`：`auth login` + `doctor` / `status` | 不适用 | 不适用 | **是**：内置 |
| ClearML monitor + Prometheus `/metrics` + webhook | 否 | 部分 | **是**：三者齐全 |

## 5 分钟快速上手

### 1. 无需 `gcloud` 即可生成 ADC 凭据

```bash
uv tool install "clearml-colab-autoscaler @ git+https://github.com/rxho/clearml-colab-autoscaler.git"
clearml-colab-autoscaler auth login --out ./config/gcloud/primary.json
```

每个 Google 账号换一个 `--out` 重复执行即可。OAuth 客户端读取自你本机的 `google-colab-cli` 安装，本仓库不内置任何凭据。

### 2. 复制并编辑 `config.example.yaml`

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
scaler:
  metrics_port: 9108             # Docker image default: /healthz on 127.0.0.1:9108
```

### 3. 创建队列并运行预检

```bash
clearml-colab-autoscaler init-queues --config ./config/config.yaml
clearml-colab-autoscaler doctor --config ./config/config.yaml
```

### 4. 启动 sidecar 并查看状态

```bash
docker compose up -d colab-autoscaler
clearml-colab-autoscaler status --config ./config/config.yaml
```

![CLI doctor 与 status 输出](docs/assets/cli-quickstart.svg)

![资源池 Monitor 遥测面板](docs/assets/monitor-dashboard.svg)

## 核心能力

### 两次调用完成数据集准备

```python
from clearml_colab_autoscaler import declare_datasets, ensure_datasets

declare_datasets(task, {"corpus": {"url": "https://storage.example.com/corpus.tar.gz"}})  # task setup
mounts = ensure_datasets(task)   # runtime: {"corpus": "/data/corpus"}
```

指南：[数据集](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/datasets/)。

### 三行代码完成无损 GPU 升级

```python
from clearml_colab_autoscaler import MigrationHelper

with MigrationHelper(task) as migration:            # registers the abort callback
    checkpoint, generation = migration.load_parent_checkpoint()
    migration.upload_checkpoint("ckpt/latest.pt")  # final upload releases the agent
```

指南：[GPU 升级](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/gpu-upgrade/)。

### 多账号资源池

```yaml
colab:
  accounts:
    - name: primary
      credentials_file: /etc/colab/primary.json
      max_l4: 2
    - name: secondary
      credentials_file: /etc/colab/secondary.json
      max_tpu: 1
scaler:
  account_selection_policy: highest_balance   # or priority, round_robin
  min_cu_balance: 50
```

指南：[多账号资源池](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/multi-account/)。

### 原生 Colab TPU

```yaml
scaler:
  queues: [gpu-high-p0, gpu-low-p1, tpu-p0, tpu-p1]
  queue_tier_fallback:
    gpu-high-p0: [G4, A100, H100]
    gpu-low-p1: [T4]
    tpu-p0: [V5E1]
    tpu-p1: [V5E1]        # or [V6E1]
```

指南：[TPU](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/tpu/)。

### 可观测性

```yaml
scaler:
  metrics_port: 9108             # binds 127.0.0.1; the Docker image enables this by default
  webhook_url: ""          # a credential; redacted from every log line
  webhook_format: slack    # generic, slack, discord, feishu
```

指南：[可观测性](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/observability/)。

## 文档与示例

| 文档 | 内容 |
| --- | --- |
| [文档首页](https://rxho.github.io/clearml-colab-autoscaler/zh/) | 概览、架构、功能对照表 |
| [快速上手](https://rxho.github.io/clearml-colab-autoscaler/zh/getting-started/quickstart/) | 前置条件、公开的 worker URL、Compose sidecar |
| [多账号](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/multi-account/) | 账号池、选择策略、故障转移 |
| [TPU](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/tpu/) | `V5E1` / `V6E1` 队列与 TorchTPU 实践笔记 |
| [GPU 升级](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/gpu-upgrade/) | 先获取资源的 `MigrationHelper` 升级 |
| [数据集](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/datasets/) | `declare_datasets` + `ensure_datasets` |
| [可观测性](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/observability/) | Monitor、`/metrics`、webhook |
| [配置参考](https://rxho.github.io/clearml-colab-autoscaler/zh/reference/configuration/) | 全部 YAML 字段与环境变量覆盖 |
| [CLI 参考](https://rxho.github.io/clearml-colab-autoscaler/zh/reference/cli/) | `clearml-colab-autoscaler` 与 `clearml-colab-prefetch` |
| [故障排查](https://rxho.github.io/clearml-colab-autoscaler/zh/reference/troubleshooting/) | 412、503、TPU 超时、幽灵 worker |
| [架构](https://rxho.github.io/clearml-colab-autoscaler/zh/architecture/) | 模块划分与设计说明 |

| 示例 | 演示内容 |
| --- | --- |
| [`examples/quickstart_gpu`](examples/quickstart_gpu/) | 包含数据集、迁移和 checkpoint 的 `submit.py` + `train.py` |
| [`examples/tpu_v5e_torch`](examples/tpu_v5e_torch/) | 在 `tpu-p1` 上进行进程内原生 TorchTPU 训练 |
| [`examples/cloud_driver_plugin`](examples/cloud_driver_plugin/) | 在 ClearML 内使用 `ColabDriver.from_scaler_config(...)` |
| [`examples/docker-compose-stack`](examples/docker-compose-stack/) | sidecar、Prometheus、多账号配置、Cloudflare Tunnel |

## 开发

```bash
CUDA_VISIBLE_DEVICES='' uv sync --group docs
CUDA_VISIBLE_DEVICES='' uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy src
CUDA_VISIBLE_DEVICES='' uv run pytest --cov=clearml_colab_autoscaler --cov-fail-under=85
uv run --group docs mkdocs build --strict
```

单元测试会 mock `colab` 和 ClearML API，绝不会创建或停止真实会话。另请参阅 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md) 和 [CHANGELOG.md](CHANGELOG.md)。版本基于 `v*` 标签发布，镜像发布到 `ghcr.io/rxho/clearml-colab-autoscaler`。

## 合规与免责声明

你需要自备 Google Colab Pro 或 Pro+ 订阅以及自己的 `google-colab-cli` 安装，并有责任遵守 Google Colab 的服务条款。`clearml-colab-autoscaler` 是一个独立的、采用 MIT 许可的社区项目，与 Google 和 ClearML 没有关联，也未获得它们的认可或背书。

## 许可证

[MIT](LICENSE)
