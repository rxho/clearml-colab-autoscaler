# Quickstart

## Prerequisites

- A ClearML server you can reach from the scaler (LAN address) and from the public internet (three HTTPS hostnames, see below).
- One or more Google Colab Pro / Pro+ accounts.
- [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) 0.8.x on `PATH` for a real deployment.
- Docker and Docker Compose for the sidecar, or Python 3.10-3.13 with `uv` to run from source.

The unit tests never call `colab`. `--dry-run` does not create or stop a runtime, but it does query `colab sessions`.

## 1. Log in without `gcloud`

```bash
uv tool install "clearml-colab-autoscaler @ git+https://github.com/rxho/clearml-colab-autoscaler.git"
clearml-colab-autoscaler auth login --out ./config/gcloud/primary.json
```

This runs an OAuth2 PKCE flow in the browser and writes a standard `authorized_user` ADC file with mode `0600`. The OAuth client is read from your `google-colab-cli` installation; nothing is embedded in this repository. Repeat with another `--out` path per account. `--force` allows overwriting, `--no-verify` skips the post-login `colab usage` check.

## 2. Public worker URLs

The scaler runs next to ClearML and dials the LAN hosts:

```yaml
clearml:
  api_server: http://apiserver:8008
  web_server: http://webserver:8080
  files_server: http://fileserver:8081
```

A Colab VM is on the public internet and cannot resolve those names, so the bootstrap hands it three other hosts:

```yaml
clearml:
  worker_api_server: https://clearml-api.example.com
  worker_web_server: https://clearml.example.com
  worker_files_server: https://clearml-files.example.com
```

Each one falls back to its LAN counterpart when empty. `doctor` warns when a worker host looks internal.

!!! note "Why three hostnames, not one"
    The ClearML SDK on the VM talks to the **API host** and the **files host** directly; the web UI host is only used for links. Proxying everything through the web server's `/api` rewrite breaks file uploads and long polling. Give the API server and the files server their own hostnames.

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

Cloudflare's free plan caps a single **request body** at 100 MB. That limit is on what the VM **uploads** through `worker_files_server`: one artifact or checkpoint over 100 MB is rejected with `413 Payload Too Large`. Keep each uploaded file under 100 MB, split large artifacts, or set ClearML `output_uri` to an S3, R2, or GCS bucket so artifacts upload to object storage directly and bypass the tunnel. Downloads are not limited; see [Troubleshooting](../reference/troubleshooting.md#cloudflare-tunnel-100-mb-request-limit).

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

Repeat the first block for `clearml.example.com` pointing at `webserver:8080`.

## 3. Write the config

```bash
cp config.example.yaml ./config/config.yaml
```

Fill in `access_key` / `secret_key` (or export `CLEARML_API_ACCESS_KEY` / `CLEARML_API_SECRET_KEY`) and the three `worker_*` hosts. Keep the file outside git. Every field is listed in the [Configuration reference](../reference/configuration.md); every field also has a `COLAB_SCALER_<FIELD>` environment override.

The `pools:` block decides which queues get which Colab tiers. The example file has four pools, three GPU and one TPU. For one queue a single pool is the whole file:

```yaml
pools:
  - name: main            # one queue; L4 first, T4 when Colab offers no L4
    queues: [main]
    tiers: [L4, T4]
```

Pools are served in the order they are listed, every queue belongs to exactly one pool, and a pool uses either GPU or TPU tiers, never both. Trim the example to the pools you need; `init-queues` creates the queues they name.

## 4. Create the queues and check everything

```bash
clearml-colab-autoscaler init-queues --config ./config/config.yaml
clearml-colab-autoscaler doctor --config ./config/config.yaml
```

`doctor` prints a PASS / WARN / FAIL table for the config, `state_dir`, the `colab` binary, the ClearML API, the pools, the watched queues, the worker URLs, and every account. It exits non-zero on any FAIL. `--json` prints machine-readable output.

## 5. Run the sidecar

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

Paste the `colab-autoscaler` service from `deploy/compose.colab-scaler.yaml` into your ClearML `compose.yaml`, or use the reference stack under `examples/docker-compose-stack/`.

```bash
# decide once without creating or stopping anything
docker compose run --rm colab-autoscaler --config /config/config.yaml --dry-run --once
docker compose up -d colab-autoscaler
```

`--dry-run` logs `WOULD_SPIN_UP`, `WOULD_SPIN_DOWN`, `WOULD_PREEMPT`, or `WAIT_FREE_WORKER`. `--once` runs a single tick and exits. `--poll-interval` overrides `poll_interval_seconds`.

## 6. Inspect

```bash
clearml-colab-autoscaler status --config ./config/config.yaml
docker compose ps colab-autoscaler   # shows (healthy) via container-local /healthz
```

`status` is read-only: accounts and balances, managed and unmanaged sessions, workers with their state, and the queue backlog.

![CLI doctor and status](../assets/cli-quickstart.svg)

## Next

- [Multi-account pool](../guides/multi-account.md)
- [Native TPU queues](../guides/tpu.md)
- [Observability: monitor, `/metrics`, webhooks](../guides/observability.md)
