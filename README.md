# clearml-colab-autoscaler

v0.7.0: unit-tested and dry-run verified against ClearML Server 2.4+. Adds zero-friction command-line tools `auth login`, `init-queues`, `doctor`, and `status` while the classic flag-only invocation keeps working unchanged, and closes the ghost-worker recovery loop: a task re-enqueued after an eviction can no longer be grabbed by the dying agent, and recovery along one task lineage stops at a configurable cap. See [Architecture](docs/architecture.md) and the [Changelog](CHANGELOG.md).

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
- Optional preemption requires `enable_preemption` and an explicit `preemptible` tag. Reset never deletes external artifacts or output models, and a blocked queue never preempts a worker from the other accelerator family.
- Native multi-account pools (`colab.accounts`, optional): one scaler reconciles slots across every configured Google account, so there are no double spin-ups. Each account has its own ADC file (`credentials_file` -> `GOOGLE_APPLICATION_CREDENTIALS`) and an isolated `google-colab-cli` session store (`--config`). Allocation fails over to the next account on HTTP 412/503, per-account L4/TPU caps, account-tier cooldowns, or low CU balance, choosing accounts by `account_selection_policy` (`highest_balance`, `priority`, or `round_robin`). Create, bootstrap, keepalive, stop, and orphan cleanup are always routed to the owning account. Omitting `colab.accounts` keeps single-account behavior unchanged.
- Ghost-worker recovery: a task bound to a managed worker that vanished from both `colab sessions` and ClearML is recovered after `ghost_worker_grace_seconds` (default 120). Recovery waits while the stopped worker is still listed online, so a terminating agent cannot dequeue the fresh task, and stops after `max_orphan_recoveries` (default 3) along one task lineage.
- Redacted runtime log forwarding sends warnings, errors, and key lifecycle events to the persistent monitor task console; noisy per-tick messages and monitor self-logs are excluded.
- Post-create orphan cleanup uses pre/post endpoint snapshots and unassigns only new same-tier `[?]` endpoints (or stops the exact newly named session), never siblings or other tiers.
- Non-blocking per-lane spin-up (`async_spin_up`, default on) launches independent GPU and TPU lanes concurrently without blocking reconciliation. `--once` stays synchronous, and shutdown never kills an in-flight Colab allocation.
- Native Colab TPU queues (`V5E1` / `V6E1`): TPU queues and GPU queues are validated to be strictly isolated, TPU runtimes provision with `colab new --tpu`, launch `clearml-agent --cpu-only` with `PJRT_DEVICE=TPU`, get `cml-colab:tpu:<TIER>:...` worker ids, are capped by `max_account_tpu`, and never take `--high-mem` or NVML-based alerts.
- Orphan recovery with `orphan_recovery_mode` (default `clone_if_progress`): when a worker is stopped or suddenly evicted (`SESSION_GONE`) while its task is `in_progress`, the task is stopped and cloned with `org_pip` restored if it has artifacts or `last_iteration > 0`, so checkpoints on the Fileserver survive; bare dequeues are still reset-and-requeued. Recoveries are idempotent via `state.recovered_orphans`.
- Optional dataset prefetch (`data_cache.enable_prefetch`, default off) hydrates datasets of upcoming queued tasks while the current job still runs, with parallel downloads and a hard disk-waterline guard. Resident machines list existing dataset locations in `data_cache.local_map` (or `CLEARML_DATA_LOCAL_MAP`): those are symlinked into place with zero downloads and are never evicted.
- Datasets are declared once and hydrated in two calls (see the example below). Presigned query strings never reach logs or cache metadata, and refreshed presigned URLs for the same object hit the existing cache.
- Redacts `proxy-token`, `colab-runtime-proxy-token`, `secret_key`, `CLEARML_API_SECRET_KEY`, and `git_pass` from logs and errors.
- `SIGINT` / `SIGTERM` stop keepalive threads only. A container restart does not stop running Colab sessions.

Worker ids match ClearML's pattern:

```text
{workers_prefix}:{resource_name}:{tier}:{session_name}
cml-colab:gpu:L4:cml-colab-l4-a1b2c3
```

## Datasets in two calls

Training code only needs two calls. Declare the datasets once when the task is
created, then hydrate them at runtime:

```python
from clearml_colab_autoscaler import declare_datasets, ensure_datasets

# Step 1 (task setup): publish a validated `datasets` config object.
declare_datasets(task, {
    "speech_corpus": {
        "url": "https://storage.example.com/datasets/speech_corpus.tar.gz",
        "sha256": "<digest>",          # optional; refreshed presigned URLs are fine
        "size_gb": 6.5,                # optional early disk-guard estimate
        "strip_components": 1,         # optional, tar/zip only
    },
})

# Step 2 (training runtime): hydrate everything and get mount paths.
mounts = ensure_datasets(task)         # reads the task's `datasets` config
data_dir = mounts["speech_corpus"]     # e.g. /data/speech_corpus
```

`ensure_datasets` reuses `local_map` / `CLEARML_DATA_LOCAL_MAP` and
`CLEARML_DATA_SEARCH_DIRS` copies with zero downloads, hits the managed cache
on fingerprint match, and otherwise downloads in parallel under a hard
disk-waterline guard (`CLEARML_DATA_MIN_FREE_GB` / `CLEARML_DATA_MIN_FREE_PCT`,
defaults 5 GB / 5% in foreground mode). On a resident machine with tight disk,
set the env vars the worker bootstrap already injects
(`CLEARML_DATA_CACHE_ROOT`, `CLEARML_DATA_MOUNT_ROOT`) so every process shares
one cache.

## Multiple Colab accounts

Create one ADC file per Google account and mount each read-only:

```bash
CLOUDSDK_CONFIG=/tmp/gcloud-acct2 gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
# repeat per account with a distinct CLOUDSDK_CONFIG directory so accounts do
# not overwrite each other; copy each application_default_credentials.json to
# its mounted path.
```

```yaml
colab:
  accounts:
    - name: primary
      credentials_file: /etc/colab/primary/adc.json
      max_l4: 2
    - name: secondary
      credentials_file: /etc/colab/secondary/adc.json
      max_l4: 1
scaler:
  account_selection_policy: highest_balance
```

Account names must match `[A-Za-z0-9][A-Za-z0-9._-]{0,31}`. With more than one
enabled account, each account that sets `credentials_file` gets its own session
store under `state_dir/accounts/<name>/sessions.json` unless `config_path` is
set; enabled accounts may never share a session store or a credentials file.
`COLAB_SCALER_ACCOUNTS` accepts the same list as JSON.

## Requirements

- Python 3.10-3.13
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

## Health, metrics, and alerts

Set `metrics_port` to serve two endpoints from the standard library, with no
extra dependency:

| Endpoint | Content |
| --- | --- |
| `/healthz` | `200` while ClearML is reachable and the last tick is younger than `health_stale_seconds`, otherwise `503` |
| `/metrics` | Prometheus text: queue backlog, sessions per account and tier, compute-unit balance and burn rate, spin-up and orphan-recovery counters |

Both are unauthenticated. Bind to a private interface with `metrics_bind` or
keep the port off the public network. The Docker image's `HEALTHCHECK` calls
`/healthz` when `COLAB_SCALER_METRICS_PORT` is set.

To forward alerts to a chat webhook, set `webhook_url` and `webhook_format`
(`generic`, `slack`, `discord`, or `feishu`). The pool monitor's three
diagnostics, a balance below `min_cu_balance`, orphan recoveries, the recovery
cap, and failed spin-ups are sent; the same event on the same subject is
dropped for `webhook_cooldown_seconds`. The URL is treated as a secret and
never appears in logs. Delivery is synchronous, so a slow webhook can hold a
tick for up to `webhook_timeout_seconds`.

`--once` runs a single tick and exits. `--poll-interval` overrides the config interval (default 15 seconds).

The flag-only form above is the `run` subcommand written short; both are equivalent. `--version` prints the version.

## Command line

| Command | What it does |
| --- | --- |
| `run` | Reconcile the pool until stopped (the default when only flags are given) |
| `auth login --out <adc.json>` | Mint a Google ADC file for one Colab account with an OAuth2 PKCE flow, without `gcloud` |
| `init-queues --config <file>` | Create the ClearML queues the scaler watches that do not exist yet |
| `doctor --config <file>` | Pre-flight checks: config, `state_dir`, `colab`, ClearML API and queues, worker URLs, each account |
| `status --config <file>` | Read-only view of accounts, sessions, workers, and queue backlog |

```bash
# One ADC file per Google account. Refuses to overwrite unless --force is given.
uv run clearml-colab-autoscaler auth login --out /etc/colab/primary/adc.json

uv run clearml-colab-autoscaler init-queues --config /path/to/colab-autoscaler.yaml --dry-run
uv run clearml-colab-autoscaler doctor --config /path/to/colab-autoscaler.yaml
uv run clearml-colab-autoscaler status --config /path/to/colab-autoscaler.yaml --json
```

`auth login` takes the OAuth client from the installed `google-colab-cli`; no client id or secret is embedded in this
repository. It writes the file with mode `0600` and never prints tokens. `doctor` exits non-zero when any check
fails and prints warnings for worker URLs that Colab VMs cannot reach.

## Docker Compose

`deploy/compose.colab-scaler.yaml` pulls the prebuilt image and does not mount the source tree or install dependencies at startup. Paste the service into the existing ClearML `compose.yaml` and reuse that stack's `backend` network. Add `depends_on: [apiserver]` if the scaler should wait for the API.

```yaml
image: ghcr.io/rxho/clearml-colab-autoscaler:latest
```

Pull that public image directly. Mount only the config, ADC credentials, Colab CLI state, and scaler state. Smoke-test a decision tick without creating or stopping a VM:

```bash
docker compose run --rm colab-autoscaler --config /config/config.yaml --dry-run --once
```

GitHub Actions tests every pull request on Python 3.10-3.13, builds the image without publishing, and publishes `latest` and `sha-<short>` on `main`, and semver tags for `v*` releases, to `ghcr.io/rxho/clearml-colab-autoscaler`.

## Development

```bash
CUDA_VISIBLE_DEVICES='' uv sync
CUDA_VISIBLE_DEVICES='' uv run pytest -v
CUDA_VISIBLE_DEVICES='' uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
CUDA_VISIBLE_DEVICES='' uv run pytest --cov=clearml_colab_autoscaler --cov-fail-under=85
```

The unit tests mock `colab` and the ClearML API. They must not create or stop a live session.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and commit conventions, and [SECURITY.md](SECURITY.md) for reporting vulnerabilities. Releases are cut from `v*` tags; the changelog lives in [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).
