# clearml-colab-autoscaler

[![CI](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml/badge.svg)](https://github.com/rxho/clearml-colab-autoscaler/actions/workflows/ci-docker.yml)
[![Release](https://img.shields.io/github/v/release/rxho/clearml-colab-autoscaler)](https://github.com/rxho/clearml-colab-autoscaler/releases)
[![GHCR Image](https://img.shields.io/badge/ghcr.io-multi--arch-blue?logo=docker)](https://github.com/rxho/clearml-colab-autoscaler/pkgs/container/clearml-colab-autoscaler)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![Typing](https://img.shields.io/badge/typing-mypy%20%7C%20PEP%20561-brightgreen)](https://github.com/rxho/clearml-colab-autoscaler/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/rxho/clearml-colab-autoscaler)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-526CFE?logo=materialformkdocs&logoColor=white)](https://rxho.github.io/clearml-colab-autoscaler/)

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

**Google Colab Pro+ の GPU / TPU（単一・複数アカウント対応）を ClearML のオンデマンド計算プールとして活用できます。ローカルや無料の GPU を優先し、キューが溜まったときだけ Colab を自動でスケールアウトします。**

なお、ドキュメントサイトは英語と簡体字中国語（`/zh/`）で提供されています。

ClearML のキューを監視し、上限内で Colab ランタイムを `google-colab-cli`（`colab --auth=adc`）で自動起動・停止します。自分が作成していない Colab セッションには一切手を出しません。

## アーキテクチャ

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

LAN 上のスケーラーは `http://apiserver:8008` と通信します。Colab VM はパブリックインターネット上にあるため、ブートストラップ済みの各 VM には、これらの LAN 名の代わりに `worker_api_server`、`worker_web_server`、`worker_files_server` が渡されます。

## `clearml-colab-autoscaler` を選ぶ理由

| 機能 | Colab notebook の手動運用 | ClearML 公式クラウド autoscaler | `clearml-colab-autoscaler` |
| --- | --- | --- | --- |
| 複数アカウントの Colab フェイルオーバー | 手動 | なし | **あり**: `highest_balance`、`priority`、`round_robin` |
| ネイティブ Colab TPU v5e / v6e の分離 | 手動 | なし | **あり**: `tpu-p0` / `tpu-p1` レーン。GPU 系と TPU 系がキューを共有することはありません |
| ローテーション式 Jupyter keepalive | 手動 | なし | **あり**: kernel のハートビートをローテーション |
| T4 から中級 GPU へのロスレスなライブアップグレード（`tasks.reset` 不要） | なし | なし | **あり**: 確保、クローン、切り替えの順で実行 |
| キューの重なりを利用した重複ゼロのデータセット取得 | なし | なし | **あり**: `clearml-colab-prefetch` |
| アーティファクトを保持するゴースト worker のリカバリー | なし | なし | **あり**: `org_pip` を引き継いでクローン、系統ごとに上限あり |
| `gcloud` 不要の `auth login` + `doctor` / `status` | 該当なし | 該当なし | **あり**: 内蔵 |
| ClearML monitor + Prometheus `/metrics` + webhook | なし | 一部 | **あり**: 3 つすべて |

## 5 分でクイックスタート

### 1. `gcloud` なしで ADC 認証情報を発行

```bash
uv tool install "clearml-colab-autoscaler @ git+https://github.com/rxho/clearml-colab-autoscaler.git"
clearml-colab-autoscaler auth login --out ./config/gcloud/primary.json
```

Google アカウントごとに `--out` を変えて繰り返してください。OAuth クライアントはお使いの `google-colab-cli` のインストールから読み込まれ、このリポジトリには何も埋め込まれていません。

### 2. `config.example.yaml` をコピーして編集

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
  - name: main                   # キューは 1 つ。まず L4、Colab が L4 を出さなければ T4
    queues: [main]
    tiers: [L4, T4]
scaler:
  metrics_port: 9108             # Docker image default: /healthz on 127.0.0.1:9108
```

プールはキューと、そこで依頼できる Colab のティアを結びつけます。キューが 1 つなら
このファイルだけで動きます。TPU レーンを含む 4 プール構成は `config.example.yaml`
を参照してください。

### 3. キューを作成して事前チェックを実行

```bash
clearml-colab-autoscaler init-queues --config ./config/config.yaml
clearml-colab-autoscaler doctor --config ./config/config.yaml
```

### 4. サイドカーを起動して状態を確認

`deploy/compose.colab-scaler.yaml` の `colab-autoscaler` サービスを、ClearML の `compose.yaml` に貼り付けてください。`examples/docker-compose-stack/` の参照用スタックを使っても構いません。

```bash
docker compose up -d colab-autoscaler
clearml-colab-autoscaler status --config ./config/config.yaml
```

![CLI の doctor と status](docs/assets/cli-quickstart.svg)

![プール Monitor のテレメトリ](docs/assets/monitor-dashboard.svg)

## 主な機能

### 2 回の呼び出しでデータセットを準備

```python
from clearml_colab_autoscaler import declare_datasets, ensure_datasets

declare_datasets(
    task, {"corpus": {"url": "https://storage.example.com/corpus.tar.gz"}}
)  # task setup
mounts = ensure_datasets(task)  # runtime: {"corpus": "/data/corpus"}
```

ガイド: [データセット](https://rxho.github.io/clearml-colab-autoscaler/guides/datasets/)。

### 3 行でロスレスな GPU アップグレード

```python
from clearml_colab_autoscaler import MigrationHelper

with MigrationHelper(task) as migration:  # registers the abort callback
    checkpoint, generation = migration.load_parent_checkpoint()
    migration.upload_checkpoint("ckpt/latest.pt")  # final upload releases the agent
```

ガイド: [GPU アップグレード](https://rxho.github.io/clearml-colab-autoscaler/guides/gpu-upgrade/)。

### マルチアカウントプール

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

ガイド: [マルチアカウントプール](https://rxho.github.io/clearml-colab-autoscaler/guides/multi-account/)。

### GPU と TPU のプール

```yaml
pools:                           # この順に扱う。各プールは 1 種類のアクセラレータのみ
  - name: gpu-high
    queues: [gpu-high-p0, gpu-high-p1]
    tiers: [G4, A100, H100]
    min_cu_balance: 100          # CU 残高が 100 を切ると高価なティアは待機
  - name: gpu-low
    queues: [gpu-low-p0, gpu-low-p1]
    tiers: [L4, T4]
    max_workers: 2               # プール単位の上限。全体の max_workers は別に効く
  - name: tpu
    queues: [tpu-p0, tpu-p1]
    tiers: [V5E1]                # または [V6E1]
colab:
  tier_limits: {L4: 2}           # アカウント単位。稼働中の全セッションを数える
  max_account_tpu: 1
```

ガイド: [TPU](https://rxho.github.io/clearml-colab-autoscaler/guides/tpu/)。

### オブザーバビリティ

```yaml
scaler:
  metrics_port: 9108             # binds 127.0.0.1; the Docker image enables this by default
  webhook_url: ""          # a credential; redacted from every log line
  webhook_format: slack    # generic, slack, discord, feishu
```

ガイド: [オブザーバビリティ](https://rxho.github.io/clearml-colab-autoscaler/guides/observability/)。

## ドキュメントとサンプル

| ドキュメント | 内容 |
| --- | --- |
| [ドキュメント ホーム](https://rxho.github.io/clearml-colab-autoscaler/) | 概要、アーキテクチャ、機能一覧 |
| [クイックスタート](https://rxho.github.io/clearml-colab-autoscaler/getting-started/quickstart/) | 前提条件、外部公開用 worker URL、Compose サイドカー |
| [マルチアカウント](https://rxho.github.io/clearml-colab-autoscaler/guides/multi-account/) | アカウントプール、選択ポリシー、フェイルオーバー |
| [TPU](https://rxho.github.io/clearml-colab-autoscaler/guides/tpu/) | `V5E1` / `V6E1` キューと TorchTPU の実践ノート |
| [GPU アップグレード](https://rxho.github.io/clearml-colab-autoscaler/guides/gpu-upgrade/) | 新しい GPU を先に確保してから切り替える `MigrationHelper` による無停止アップグレード |
| [データセット](https://rxho.github.io/clearml-colab-autoscaler/guides/datasets/) | `declare_datasets` + `ensure_datasets` |
| [オブザーバビリティ](https://rxho.github.io/clearml-colab-autoscaler/guides/observability/) | Monitor、`/metrics`、webhook |
| [設定リファレンス](https://rxho.github.io/clearml-colab-autoscaler/reference/configuration/) | すべての YAML フィールドと環境変数による上書き |
| [CLI リファレンス](https://rxho.github.io/clearml-colab-autoscaler/reference/cli/) | `clearml-colab-autoscaler` と `clearml-colab-prefetch` |
| [トラブルシューティング](https://rxho.github.io/clearml-colab-autoscaler/reference/troubleshooting/) | 412、503、TPU のタイムアウト、ゴースト worker |
| [アーキテクチャ](https://rxho.github.io/clearml-colab-autoscaler/architecture/) | モジュール構成と設計メモ |

| サンプル | 内容 |
| --- | --- |
| [`examples/quickstart_gpu`](examples/quickstart_gpu/) | データセット、マイグレーション、チェックポイントを含む `submit.py` + `train.py` |
| [`examples/tpu_v5e_torch`](examples/tpu_v5e_torch/) | `tpu-p1` でのプロセス内ネイティブ TorchTPU トレーニング |
| [`examples/cloud_driver_plugin`](examples/cloud_driver_plugin/) | ClearML 内での `ColabDriver.from_scaler_config(...)` の利用 |
| [`examples/docker-compose-stack`](examples/docker-compose-stack/) | サイドカー、Prometheus、マルチアカウント設定、Cloudflare Tunnel |

## 開発

```bash
CUDA_VISIBLE_DEVICES='' uv sync --group docs
CUDA_VISIBLE_DEVICES='' uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy src
CUDA_VISIBLE_DEVICES='' uv run pytest --cov=clearml_colab_autoscaler --cov-fail-under=85
uv run --group docs mkdocs build --strict
```

ユニットテストは `colab` と ClearML API をモックしており、実際のセッションを作成したり停止したりすることはありません。[CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CHANGELOG.md](CHANGELOG.md) も参照してください。リリースは `v*` タグから切り出され、イメージは `ghcr.io/rxho/clearml-colab-autoscaler` に公開されます。

## コンプライアンスと免責事項

Google Colab Pro / Pro+ の契約と google-colab-cli の準備は利用者側で行い、Google Colab の利用規約を遵守してください。本プロジェクトは MIT ライセンスの独立したコミュニティ製ツールであり、Google および ClearML とは無関係です。

## ライセンス

[MIT](LICENSE)
