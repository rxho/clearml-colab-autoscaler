# clearml-colab-autoscaler

v0.3.1: unit-tested and dry-run verified against ClearML Server 2.4+. Adds pool observability: `colab usage` balance and burn-rate curves, idle-burn accounting, GPU utilization/power diagnostics, and optional low-balance fuses (`min_cu_balance`, `high_tier_min_cu_balance`) published to a long-lived ClearML monitor task without `Task.init()`. A shutdown race that could leave a freshly dequeued task stuck `in_progress` is now detected and the task is recovered automatically. See [Architecture](docs/architecture.md).

ClearML [`CloudDriver`](https://github.com/clearml/clearml) plugin and multi-priority Colab GPU pool autoscaler. It runs next to a self-hosted ClearML server or locally via `uv`, and allocates Colab runtimes with `google-colab-cli` (`colab --auth=adc`).

The scaler on the LAN talks to `http://apiserver:8008`. Colab VMs are on the public internet, so each bootstrapped VM receives `worker_api_server`, `worker_web_server`, and `worker_files_server` instead of those LAN names.

## What it does

- Implements `ColabDriver(CloudDriver)` (`kind == "Colab"`) with tier fallback `L4 → G4 → T4`.
- Refuses to count a transient `colab sessions` failure as an empty fleet.
- Skips `L4` when the **account-wide** L4 count, including unmanaged sessions such as `manual-*`, is at `max_account_l4`.
- Never wraps `colab new` in a short timeout, and sets `COLAB_CLI_ASSIGN_RETRIES=0` so `503` / `TooManyAssignmentsError` returns immediately.
- Stops a VM immediately if agent bootstrap fails after allocation.
- Refuses `spin_down_worker` unless the session id starts with `session_prefix` (default `cml-colab-`). Sibling sessions are untouchable.
- Keeps the Jupyter kernel awake with a rotating heartbeat. Detached `nohup` does not count as kernel activity.
- Waits for an idle external worker (`free_worker_grace_seconds`, default 60) and at least `min_queue_wait_seconds` (default 15) before paying for a VM.
- Scales idle managed workers down after `idle_timeout_minutes` (default 15). A tier listed in `tier_idle_timeout_minutes` with `0` stays warm until the age drain.
- Matches supply to the queues a worker actually listens to. `queue_tier_fallback` limits which GPUs a queue may request, and `tier_queues` is chosen only after that GPU is assigned.
- Optional GPU upgrade (`enable_gpu_upgrade`, default off) acquires the larger runtime first, then clones a `migratable` task. It never calls `tasks.reset` and never stops the source until the clone is running.
- Drains workers at `max_worker_age_hours` (default 15) without killing a running task. The VM stops as soon as it is idle, and any task the worker dequeued during the shutdown race is stopped, reset, and requeued automatically.
- Optional preemption requires `enable_preemption` and an explicit `preemptible` tag. Reset never deletes external artifacts or output models.
- Redacts `proxy-token`, `colab-runtime-proxy-token`, `secret_key`, `CLEARML_API_SECRET_KEY`, and `git_pass` from logs and errors.
- `SIGINT` / `SIGTERM` stop keepalive threads only. A container restart does not stop running Colab sessions.

Worker ids match ClearML's pattern:

```text
{workers_prefix}:{resource_name}:{tier}:{session_name}
cml-colab:gpu:L4:cml-colab-l4-a1b2c3
```

## Requirements

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- `colab` on `PATH` for a real deployment (`uv tool install google-colab-cli`)
- Application Default Credentials for `colab --auth=adc`
- A ClearML server and API credentials

Tests do not call `colab` and do not need a GPU.

## Install

```bash
uv sync
```

## Configure

```bash
cp config.example.yaml /path/to/colab-autoscaler.yaml
# edit worker_* URLs and credentials outside the repository
```

Environment overrides:

- `CLEARML_API_HOST`, `CLEARML_WEB_HOST`, `CLEARML_FILES_HOST`
- `CLEARML_API_ACCESS_KEY`, `CLEARML_API_SECRET_KEY`, `CLEARML_AUTH_TOKEN`
- `COLAB_SCALER_<FIELD>` for any config field, for example `COLAB_SCALER_MAX_WORKERS=4` or `COLAB_SCALER_QUEUES=colab-p0,colab-p1`

`COLAB_SCALER_*` wins over the YAML file. Do not commit filled-in credentials.

## Run

```bash
uv run clearml-colab-autoscaler --config /path/to/colab-autoscaler.yaml --dry-run --once
uv run clearml-colab-autoscaler --config /path/to/colab-autoscaler.yaml
```

`--dry-run` queries ClearML and `colab sessions`, then logs `WOULD_SPIN_UP`, `WOULD_SPIN_DOWN`, `WOULD_PREEMPT`, or `WAIT_FREE_WORKER`. It does not create or stop VMs and does not preempt tasks.

`--once` runs a single tick and exits. `--poll-interval` overrides the config interval (default 15 seconds).

## Docker Compose

`deploy/compose.colab-scaler.yaml` pulls the prebuilt image and does not mount the source tree or install dependencies at startup. Paste the service into the existing ClearML `compose.yaml` and reuse that stack's `backend` network. Add `depends_on: [apiserver]` if the scaler should wait for the API.

```yaml
image: ghcr.io/rxho/clearml-colab-autoscaler:latest
```

Pull that public image directly. Mount only the config, ADC credentials, Colab CLI state, and scaler state. Smoke-test a decision tick without creating or stopping a VM:

```bash
docker compose run --rm colab-autoscaler --config /config/config.yaml --dry-run --once
```

GitHub Actions publishes `latest` and `sha-<short>` on `main`, and semver tags for `v*` releases, to `ghcr.io/rxho/clearml-colab-autoscaler`.

## Development

```bash
CUDA_VISIBLE_DEVICES='' uv sync
CUDA_VISIBLE_DEVICES='' uv run pytest -v
CUDA_VISIBLE_DEVICES='' uv run ruff check src tests
```

The unit tests mock `colab` and the ClearML API. They must not create or stop a live session.

## License

MIT. See [LICENSE](LICENSE).
