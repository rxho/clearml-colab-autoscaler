# clearml-colab-autoscaler

[![CI](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml/badge.svg)](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml)
[![Release](https://img.shields.io/github/v/release/rxho/clearml-colab-autoscaler)](https://github.com/rxho/clearml-colab-autoscaler/releases)
[![GHCR Image](https://img.shields.io/badge/ghcr.io-multi--arch-blue?logo=docker)](https://github.com/rxho/clearml-colab-autoscaler/pkgs/container/clearml-colab-autoscaler)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![Typing](https://img.shields.io/badge/typing-mypy%20%7C%20PEP%20561-brightgreen)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/rxho/clearml-colab-autoscaler)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-526CFE?logo=materialformkdocs&logoColor=white)](https://rxho.github.io/clearml-colab-autoscaler/zh/)

[English](README.md) | **简体中文** | [日本語](README.ja.md)

**用 Google Colab Pro+ 的 GPU 和 TPU 按需扩缩一个 ClearML 算力池。本地和免费的 GPU 优先接任务，只有队列积压时才自动起 Colab。**

本工具监听 ClearML 队列，按需扩缩一个有上限的 Colab runtime 池，通过 `google-colab-cli`（`colab --auth=adc`）申请 runtime。它不会动不是自己创建的 Colab 会话。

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

scaler 在局域网内，访问的是 `http://apiserver:8008`。Colab VM 在公网上，所以每台完成引导的 VM 拿到的是 `worker_api_server`、`worker_web_server` 和 `worker_files_server` 这组对外地址，而不是局域网内的名字。

## 为什么用 `clearml-colab-autoscaler`？

| 能力 | 手动用 Colab notebook | ClearML 官方云 autoscaler | `clearml-colab-autoscaler` |
| --- | --- | --- | --- |
| 多账号 Colab 故障转移 | 手动 | 否 | **是**：`highest_balance`、`priority`、`round_robin` |
| 原生 Colab TPU v5e / v6e 隔离 | 手动 | 否 | **是**：`tpu-p0` / `tpu-p1` 通道，GPU 与 TPU 系列不共用队列 |
| 轮换式 Jupyter keepalive | 手动 | 否 | **是**：轮换 kernel 心跳 |
| T4 在线无损升到中档 GPU（无需 `tasks.reset`） | 否 | 否 | **是**：先申请、再克隆、最后切换 |
| 按队列重叠做数据集预取，不重复下载 | 否 | 否 | **是**：`clearml-colab-prefetch` |
| 幽灵 worker 恢复且保留 artifact | 否 | 否 | **是**：带 `org_pip` 克隆，每个谱系有数量上限 |
| 不装 `gcloud` 也能 `auth login` + `doctor` / `status` | 不适用 | 不适用 | **是**：内置 |
| ClearML monitor + Prometheus `/metrics` + webhook | 否 | 部分 | **是**：三项都有 |

## 5 分钟快速上手

### 1. 不装 `gcloud`，直接生成 ADC 凭据

```bash
uv tool install "clearml-colab-autoscaler @ git+https://github.com/rxho/clearml-colab-autoscaler.git"
clearml-colab-autoscaler auth login --out ./config/gcloud/primary.json
```

每个 Google 账号换一个 `--out` 再跑一次。OAuth 客户端从你本机安装的 `google-colab-cli` 读取，本仓库不内置任何凭据。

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
pools:
  - name: main                   # 一个队列；优先 L4，Colab 给不出 L4 时退到 T4
    queues: [main]
    tiers: [L4, T4]
scaler:
  metrics_port: 9108             # Docker image default: /healthz on 127.0.0.1:9108
```

pool 把一组队列和它们可申请的 Colab 档位绑在一起。单队列场景这一份文件就够了；
`config.example.yaml` 给出了带 TPU lane 的四 pool 完整布局。

### 3. 创建队列并做一次预检

```bash
clearml-colab-autoscaler init-queues --config ./config/config.yaml
clearml-colab-autoscaler doctor --config ./config/config.yaml
```

### 4. 启动 sidecar 并查看状态

把 `deploy/compose.colab-scaler.yaml` 里的 `colab-autoscaler` 服务粘贴到你 ClearML 的 `compose.yaml` 中，或者直接用 `examples/docker-compose-stack/` 里的参考栈。

```bash
docker compose up -d colab-autoscaler
clearml-colab-autoscaler status --config ./config/config.yaml
```

![CLI doctor 与 status 输出](docs/assets/cli-quickstart.svg)

![资源池 Monitor 面板](docs/assets/monitor-dashboard.svg)

## 核心能力

### 两次调用搞定数据集缓存

```python
from clearml_colab_autoscaler import declare_datasets, ensure_datasets

declare_datasets(
    task, {"corpus": {"url": "https://storage.example.com/corpus.tar.gz"}}
)  # task setup
mounts = ensure_datasets(task)  # runtime: {"corpus": "/data/corpus"}
```

指南：[数据集缓存](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/datasets/)。

### 三行代码完成 GPU 无损升配

```python
from clearml_colab_autoscaler import MigrationHelper

with MigrationHelper(task) as migration:  # registers the abort callback
    checkpoint, generation = migration.load_parent_checkpoint()
    migration.upload_checkpoint("ckpt/latest.pt")  # final upload releases the agent
```

指南：[GPU 无损升配](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/gpu-upgrade/)。

### 多账号算力池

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

指南：[多账号算力池](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/multi-account/)。

### GPU 与 TPU pool

```yaml
pools:                           # 按此顺序服务；每个 pool 只用一种加速器
  - name: gpu-high
    queues: [gpu-high-p0, gpu-high-p1]
    tiers: [G4, A100, H100]
    min_cu_balance: 100          # 余额低于 100 CU 时，高档位暂停分配
  - name: gpu-low
    queues: [gpu-low-p0, gpu-low-p1]
    tiers: [L4, T4]
    max_workers: 2               # pool 级上限，仍受全局 max_workers 约束
  - name: tpu
    queues: [tpu-p0, tpu-p1]
    tiers: [V5E1]                # 或 [V6E1]
colab:
  tier_limits: {L4: 2}           # 单账号上限，按全部活跃会话计数
  max_account_tpu: 1
```

指南：[原生 TPU](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/tpu/)。

### 监控与告警

```yaml
scaler:
  metrics_port: 9108             # binds 127.0.0.1; the Docker image enables this by default
  webhook_url: ""          # a credential; redacted from every log line
  webhook_format: slack    # generic, slack, discord, feishu
```

指南：[监控与告警](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/observability/)。

## 文档与示例

文档站点还有英文版，路径不带 `/zh/` 前缀。

| 文档 | 内容 |
| --- | --- |
| [文档首页](https://rxho.github.io/clearml-colab-autoscaler/zh/) | 概览、架构、功能对照表 |
| [快速上手](https://rxho.github.io/clearml-colab-autoscaler/zh/getting-started/quickstart/) | 前置条件、对外的 worker 地址、Compose sidecar |
| [多账号算力池](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/multi-account/) | 账号池、选择策略、故障转移 |
| [原生 TPU](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/tpu/) | `V5E1` / `V6E1` 队列与 TorchTPU 实践笔记 |
| [GPU 无损升配](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/gpu-upgrade/) | 先申请资源的 `MigrationHelper` 升级 |
| [数据集缓存](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/datasets/) | `declare_datasets` + `ensure_datasets` |
| [监控与告警](https://rxho.github.io/clearml-colab-autoscaler/zh/guides/observability/) | Monitor、`/metrics`、webhook |
| [配置参考](https://rxho.github.io/clearml-colab-autoscaler/zh/reference/configuration/) | 全部 YAML 字段与环境变量覆盖 |
| [CLI 参考](https://rxho.github.io/clearml-colab-autoscaler/zh/reference/cli/) | `clearml-colab-autoscaler` 与 `clearml-colab-prefetch` |
| [故障排查](https://rxho.github.io/clearml-colab-autoscaler/zh/reference/troubleshooting/) | 412、503、TPU 超时、幽灵 worker |
| [架构](https://rxho.github.io/clearml-colab-autoscaler/zh/architecture/) | 模块划分与设计说明 |

| 示例 | 演示内容 |
| --- | --- |
| [`examples/quickstart_gpu`](examples/quickstart_gpu/) | 带数据集、迁移和 checkpoint 的 `submit.py` + `train.py` |
| [`examples/tpu_v5e_torch`](examples/tpu_v5e_torch/) | 在 `tpu-p1` 上做进程内原生 TorchTPU 训练 |
| [`examples/cloud_driver_plugin`](examples/cloud_driver_plugin/) | 在 ClearML 里使用 `ColabDriver.from_scaler_config(...)` |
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

单元测试会 mock `colab` 和 ClearML API，不会创建或停止真实会话。另见 [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md) 和 [CHANGELOG.md](CHANGELOG.md)。版本从 `v*` 标签发布，镜像推送到 `ghcr.io/rxho/clearml-colab-autoscaler`。

## 合规与免责声明

`clearml-colab-autoscaler` 是 MIT 许可的独立社区项目，与 Google 及 ClearML 无隶属或官方合作关系。Colab Pro / Pro+ 订阅和 `google-colab-cli` 由使用者自备，并须遵守 Google Colab 服务条款。

## 许可证

[MIT](LICENSE)
