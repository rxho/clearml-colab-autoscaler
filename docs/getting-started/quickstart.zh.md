# 快速上手

## 前置条件

- 一个 ClearML 服务器：scaler 通过局域网地址访问它，Colab VM 通过公网访问它（三个 HTTPS 主机名，见下文）。
- 一个或多个 Google Colab Pro / Pro+ 账号。
- 正式部署时，`PATH` 中需要有 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) 0.8.x。
- 用 Docker 和 Docker Compose 运行 sidecar，或者用 Python 3.10-3.13 加 `uv` 从源码运行。

单元测试从不调用 `colab`。`--dry-run` 不会创建或停止 runtime，但会查询 `colab sessions`。

## 1. 免装 gcloud 完成登录

```bash
uv tool install "clearml-colab-autoscaler @ git+https://github.com/rxho/clearml-colab-autoscaler.git"
clearml-colab-autoscaler auth login --out ./config/gcloud/primary.json
```

这条命令在浏览器里走 OAuth2 PKCE 流程，并写入一个权限为 `0600` 的标准 `authorized_user` ADC 文件。OAuth 客户端取自你安装的 `google-colab-cli`，本仓库不内嵌任何凭据。每个账号换一个 `--out` 路径各跑一次即可。`--force` 允许覆盖已有文件，`--no-verify` 跳过登录后的 `colab usage` 检查。

## 2. Worker 公网访问地址 { #2-public-worker-urls }

scaler 和 ClearML 部署在一起，访问的是局域网主机：

```yaml
clearml:
  api_server: http://apiserver:8008
  web_server: http://webserver:8080
  files_server: http://fileserver:8081
```

Colab VM 在公网上，解析不了这些名称，所以引导脚本会给它另外三个主机：

```yaml
clearml:
  worker_api_server: https://clearml-api.example.com
  worker_web_server: https://clearml.example.com
  worker_files_server: https://clearml-files.example.com
```

每一项留空时都回退到对应的局域网地址。主机看起来是内网地址时，`doctor` 会报 WARN。

!!! note "为什么要三个主机名而不是一个"
    VM 上的 ClearML SDK 直接和 **API 主机**、**文件主机**通信；Web UI 主机只用来生成链接。如果所有流量都经 Web 服务器的 `/api` 重写转发，文件上传和长轮询都会出问题。请给 API 服务器和文件服务器分别分配独立的主机名。

### Cloudflare Tunnel

```yaml
# /etc/cloudflared/config.yml
tunnel: <tunnel-id>
credentials-file: /etc/cloudflared/<tunnel-id>.json

ingress:
  - hostname: clearml.example.com
    service: http://webserver:8080
  - hostname: clearml-api.example.com
    service: http://apiserver:8008
  - hostname: clearml-files.example.com
    service: http://fileserver:8081
  - http_status: 404
```

Cloudflare 免费套餐把单个**请求体**限制在 100 MB。这个限制作用于 VM 经 `worker_files_server` 的**上传**：任何超过 100 MB 的 artifact 或 checkpoint 都会被拒，返回 `413 Payload Too Large`。请把每个上传文件控制在 100 MB 以内，或者拆分大 artifact，或者把 ClearML 的 `output_uri` 指向 S3、R2 或 GCS 存储桶，让 artifact 直接上传到对象存储，不经过隧道。下载不受此限制；见[故障排查](../reference/troubleshooting.md#cloudflare-tunnel-100-mb-request-limit)。

### Nginx

```nginx
server {
    listen 443 ssl;
    server_name clearml-api.example.com;
    client_max_body_size 0;          # artifact uploads
    proxy_read_timeout 3600s;        # long polls
    location / {
        proxy_pass http://apiserver:8008;
        proxy_set_header Host $host;
        proxy_http_version 1.1;
    }
}
server {
    listen 443 ssl;
    server_name clearml-files.example.com;
    client_max_body_size 0;
    location / {
        proxy_pass http://fileserver:8081;
        proxy_set_header Host $host;
    }
}
```

给 `clearml.example.com` 复制第一个 server 块，`proxy_pass` 改指向 `webserver:8080`。

## 3. 编写配置

```bash
cp config.example.yaml ./config/config.yaml
```

填入 `access_key` / `secret_key`（或导出 `CLEARML_API_ACCESS_KEY` / `CLEARML_API_SECRET_KEY`）以及三个 `worker_*` 主机。不要把这个文件提交到 git。所有字段见[配置参考](../reference/configuration.md)；每个字段都可以用 `COLAB_SCALER_<FIELD>` 环境变量覆盖。

`pools:` 决定哪些队列可以用哪些 Colab 档位。示例文件有四个 pool：三个 GPU，一个 TPU。只有一个队列时，一个 pool 就是全部配置：

```yaml
pools:
  - name: main            # 一个队列；优先 L4，Colab 给不出 L4 时退到 T4
    queues: [main]
    tiers: [L4, T4]
```

pool 按列出顺序服务，每个队列只属于一个 pool，一个 pool 要么只用 GPU 档位，要么只用 TPU 档位。按需删减示例中的 pool 即可；`init-queues` 会创建它们列出的队列。

## 4. 创建队列并检查各项配置

```bash
clearml-colab-autoscaler init-queues --config ./config/config.yaml
clearml-colab-autoscaler doctor --config ./config/config.yaml
```

`doctor` 会检查配置、`state_dir`、`colab` 可执行文件、ClearML API、pool、受监控的队列、Worker 公网访问地址和每个账号，输出一张 PASS / WARN / FAIL 表格。只要有任何 FAIL，它就以非零状态退出。`--json` 输出机器可读的结果。

## 5. 运行 sidecar

```yaml
# pasted into your ClearML compose.yaml
services:
  colab-autoscaler:
    image: ghcr.io/rxho/clearml-colab-autoscaler:latest
    restart: unless-stopped
    environment:
      COLAB_SCALER_STATE_DIR: /var/lib/clearml-colab-autoscaler
      # /healthz on 127.0.0.1:9108 is the image default; nothing to set.
      # COLAB_SCALER_METRICS_BIND: "0.0.0.0"  # only for a sibling Prometheus
    volumes:
      - ./config/config.yaml:/config/config.yaml:ro
      - ./config/gcloud:/root/.config/gcloud:ro
      - ./data/colab-cli:/root/.config/colab-cli
      - ./data/colab-autoscaler:/var/lib/clearml-colab-autoscaler
    networks: [backend]
```

把 `deploy/compose.colab-scaler.yaml` 里的 `colab-autoscaler` 服务粘贴到你的 ClearML `compose.yaml` 中；也可以直接用 `examples/docker-compose-stack/` 里的参考 stack。

```bash
# decide once without creating or stopping anything
docker compose run --rm colab-autoscaler --config /config/config.yaml --dry-run --once
docker compose up -d colab-autoscaler
```

`--dry-run` 会记录 `WOULD_SPIN_UP`、`WOULD_SPIN_DOWN`、`WOULD_PREEMPT` 或 `WAIT_FREE_WORKER`。`--once` 只跑一个 tick 就退出。`--poll-interval` 覆盖 `poll_interval_seconds` 的取值。

## 6. 查看状态

```bash
clearml-colab-autoscaler status --config ./config/config.yaml
docker compose ps colab-autoscaler   # shows (healthy) via container-local /healthz
```

`status` 只读：显示账号与余额、托管和非托管会话、worker 及其状态，以及队列积压。

![CLI 的 doctor 与 status 输出](../assets/cli-quickstart.svg)

## 下一步

- [多账号算力池](../guides/multi-account.md)
- [原生 TPU](../guides/tpu.md)
- [监控与告警](../guides/observability.md)
