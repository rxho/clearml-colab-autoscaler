# docker-compose-stack

A reference stack for the autoscaler sidecar: multi-account ADC mounts, a native TPU lane, `/metrics` for Prometheus, and a Cloudflare Tunnel snippet for the public worker URLs.

| File | Purpose |
| --- | --- |
| `compose.yaml` | `colab-autoscaler` sidecar with `COLAB_SCALER_METRICS_PORT=9108`, read-only ADC mounts, optional Prometheus |
| `prometheus.yml` | One scrape job for `colab-autoscaler:9108` |
| `colab-autoscaler.multi-account.yaml` | Two accounts, three pools (two GPU, one TPU), metrics, webhook settings |
| `cloudflared-config.example.yml` | Ingress for `clearml`, `clearml-api`, `clearml-files` |

## Start it

```bash
mkdir -p adc data/colab-cli data/colab-autoscaler
clearml-colab-autoscaler auth login --out adc/primary.json
clearml-colab-autoscaler auth login --out adc/secondary.json
# edit colab-autoscaler.multi-account.yaml: access_key, secret_key, worker_* hosts
docker compose -f examples/docker-compose-stack/compose.yaml up -d
clearml-colab-autoscaler status --config examples/docker-compose-stack/colab-autoscaler.multi-account.yaml
```

## Notes

- The `backend` network is the one created by the standard ClearML compose stack. Change its name to match yours.
- The image binds `127.0.0.1` by default. This stack sets `COLAB_SCALER_METRICS_BIND: "0.0.0.0"` because its Prometheus container scrapes `colab-autoscaler:9108`; drop that variable when you remove Prometheus. `9108` and `9090` are published on `127.0.0.1` only. `/metrics` and `/healthz` have no authentication.
- ADC files are mounted read-only. With two enabled accounts, each gets its own CLI session store under `state_dir/accounts/<name>/sessions.json`.
- `/healthz` returns `200` while ClearML is reachable and the last tick is younger than `health_stale_seconds`; the image's `HEALTHCHECK` uses it.
