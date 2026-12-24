# Architecture

## 1. Goal & Scope

Build a clean, open-source-ready, production-grade **ClearML `CloudDriver` plugin + Colab GPU Pool Autoscaler** powered by `google-colab-cli` (`colab --auth=adc`), designed to run as a Docker Compose service alongside a self-hosted ClearML server, or locally via `uv`.

This repository is a standalone open-source-ready project (English codebase, Conventional Commits, MIT license, zero private credentials or project-specific logic).

## 2. Core Design Requirements

### 2.1 Official ClearML `CloudDriver` Compatibility (`src/clearml_colab_autoscaler/driver.py`)
Implement `ColabDriver(CloudDriver)` subclassing `clearml.automation.cloud_driver.CloudDriver` (verified against `clearml>=2.4.0`), decorated with `@attr.s` (matching upstream `CloudDriver` attrs style) and implementing all 5 `@abstractmethod`s plus `from_config`:

1. `kind(self) -> str`: returns `"Colab"`.
2. `instance_type_key(self) -> str`: returns `"gpu_tier"`.
3. `instance_id_command(self) -> str`: returns `'echo "${COLAB_SESSION_NAME:-unknown}"'`.
4. `spin_up_worker(self, resource: dict, worker_prefix: str, queue_name: str, task_id: str) -> str | None`:
   - Supports **tier fallback** (`tier_fallback`, default `["L4", "G4", "T4"]`, optionally overridden by `resource.get("tier_fallback")` or single `resource.get("gpu_tier")`).
   - **Account-wide L4 cap protection**: Before attempting `L4`, lists ALL active Colab sessions via `colab --auth=adc sessions` (including non-managed sessions like `manual-*`) and counts active `Hardware: L4` sessions. If `active_l4 >= max_account_l4` (default `2`), skips `L4` and continues to the next tier (`G4`, `T4`).
   - Generates a unique, colon-free Colab session name: `{session_prefix}-{tier_lower}-{short_hex}` (e.g. `cml-colab-l4-a1b2c3`), matching ClearML's `WorkerId` regex:
     `^(?P<prefix>[^:]+):(?P<name>[^:]+):(?P<instance_type>[^:]+)(:(?P<cloud_id>[^:/]+))?$`
     so the full ClearML worker ID is:
     `{workers_prefix}:{resource_name}:{tier}:{session_name}` (e.g. `cml-colab:gpu:L4:cml-colab-l4-a1b2c3`).
   - **NEVER wraps `colab new` in a short timeout** (to prevent invisible mid-flight billing orphans from `POST /tun/m/assign`). Always passes `COLAB_CLI_ASSIGN_RETRIES=0` in subprocess env so `503` / `TooManyAssignmentsError` returns fast and cleanly.
   - Supports optional `--high-mem` for `T4` when configured (`high_mem_tiers`, default `[]` or configurable).
   - Once a session is assigned, bootstraps `clearml-agent` inside the Colab VM via `colab --auth=adc exec -s <session> --timeout 300 -f <bootstrap_script>`:
     - Writes `/root/clearml.conf` with **worker-facing** ClearML server URLs (`worker_api_server`, `worker_web_server`, `worker_files_server`, falling back to `api_server`/`web_server`/`files_server` — CRITICAL because the scaler on the self-hosted server talks to LAN `http://apiserver:8008` while Colab VMs on the internet MUST talk to public `https://clearml-api...`!), `access_key`, `secret_key`, optional `git_user`/`git_pass`, `agent.package_manager.system_site_packages: true` (so Colab's preinstalled CUDA PyTorch is reused instead of reinstalling 3 GB `torch`!), and any `extra_clearml_conf`.
     - Ensures `clearml-agent` is installed (`python3 -m pip install -q --disable-pip-version-check clearml-agent` only if not already importable).
     - Runs optional `extra_vm_bash_script` if configured.
     - Launches `clearml-agent daemon --config-file /root/clearml.conf --queue <q1> <q2> ... --foreground` detached with `nohup` (redirected to `/content/clearml_agent.log`), saving PID to `/content/clearml_agent.pid` and metadata (`session_name`, `worker_id`, `tier`, `created_at_utc`) to `/content/colab_scaler_meta.json`, with env `CLEARML_WORKER_ID=<worker_id>`.
     - If `task_id` is explicitly provided (compatibility with single-task `AutoScaler` calls), optionally runs `clearml-agent execute --id <task_id>` or lets daemon pick it up; in pool mode (`task_id=""`), daemon watches all priority queues in order (`--queue colab-p0 colab-p1 colab-p2`).
     - If bootstrap fails after VM allocation, IMMEDIATELY calls `spin_down_worker(session_name)` in a `try/except` cleanup block so no orphaned VM is ever left burning CU!
   - Starts a rotating kernel keepalive thread for `session_name` via `KeepaliveManager`.
   - Returns `session_name` (or `None` if all tiers failed allocation) and exposes structured metadata so both standard `CloudDriver` callers and `ColabPoolScaler` work seamlessly.
5. `spin_down_worker(self, instance_id: str) -> None`:
   - **IRONCLAD PREFIX GUARD**: Refuses (raises `ValueError`) if `instance_id` does NOT start with `self.session_prefix` (default `"cml-colab-"`). Non-managed sibling sessions (e.g., `manual-l4`, `notebook-t4`) are 100% untouchable!
   - Stops any active `KeepaliveManager` thread for `instance_id`.
   - Executes `colab --auth=adc stop -s <instance_id>`.
   - Verifies via `colab --auth=adc sessions` that `[<instance_id>]` is no longer present; if still listed, retries `stop` once and verifies again, logging a clear error if verification still fails.
6. **Secret & Token Redaction (`src/clearml_colab_autoscaler/redact.py`)**:
   - Every subprocess stdout/stderr, exception message, and log line MUST pass through a centralized redactor that masks:
     - `proxy-token=[^\s&'"]+` -> `proxy-token=REDACTED`
     - `colab-runtime-proxy-token[^\s&'"]*` -> `colab-runtime-proxy-token=REDACTED`
     - `secret_key` / `CLEARML_API_SECRET_KEY` / `git_pass` values if registered/present.

### 2.2 Colab CLI Wrapper & Session Parser (`src/clearml_colab_autoscaler/colab_cli.py`)
Clean, mockable wrapper around the `colab` binary (`colab_bin`, default `"colab"`, always passing `--auth=adc` or configurable `auth_mode`):
- Parses `colab --auth=adc sessions` lines matching:
  `[<session_name>] <endpoint_id> | Hardware: <hw> | Shape: <shape> | Variant: <variant>`
  while cleanly ignoring update banners (`[colab] A new version...`) and blank lines.
- **Transient error safety**: If `colab sessions` exits non-zero (e.g. `SSLEOFError`, network timeout), raises `ColabTransientError` — NEVER interprets a transient CLI error as "0 active sessions" or "session disappeared".
- **Orphan-safe command execution**: `create_session()` NEVER applies a short kill timeout to `colab new`; `stop_session()`, `list_sessions()`, and `exec_file()` have explicit, safe timeouts (`exec_file` enforces `os_timeout > exec_timeout > rotate_sec + tick_sec`, e.g. `rotate=90s`, `tick=20s`, `exec_timeout=140s`, `os_timeout=175s`, killing the subprocess process group on hard timeout).

### 2.3 Rotating Jupyter Kernel Keepalive (`src/clearml_colab_autoscaler/keepalive.py`)
Colab's idle reaper monitors Jupyter kernel activity, NOT detached `nohup` subprocesses (20–30 min idle disconnect).
- `KeepaliveManager` manages one daemon thread per active managed session (`session_name`).
- Each iteration runs a tiny Python script on the remote kernel via `colab --auth=adc exec -s <sess> --timeout 140 -f <hb_file>`:
  - Ticks every `20s` for `90s` (`flush=True`), returning lightweight agent liveness (`PID alive` / `PID dead`).
  - Wrapped in `os_timeout=175s` (enforcing invariant `os_timeout > exec_timeout > rotate_sec + tick_sec` in config validation!) so half-open WebSockets never stall past Colab's 20-min reaper.
- Tracks consecutive genuine misses ONLY when `list_sessions()` succeeds (`exit 0`) and omits `[<sess>]`; transient errors (`ColabTransientError`) are retried with backoff without stopping the keepalive loop.
- On scaler startup / restart, reconciles all existing managed sessions matching `session_prefix` from `colab sessions` and automatically attaches keepalive threads to them!

### 2.4 Multi-Priority Pool Autoscaler (`src/clearml_colab_autoscaler/scaler.py`)
`ColabPoolScaler` orchestrates ClearML `APIClient` + `ColabDriver` + `KeepaliveManager` (reusing `clearml.automation.auto_scaler.WorkerId` for worker ID parsing):

1. **Priority Queues (`queues`, default `["colab-p0", "colab-p1", "colab-p2"]`)**:
   - Inspects ClearML queues in strict priority order via `api_client.queues.get_all()`.
   - Inspects all workers via `api_client.workers.get_all()`.
   - Classifies online workers (`now - last_report_time <= worker_online_timeout_seconds`, default `120s`):
     - **Managed workers**: `WorkerId(w.id).prefix == config.workers_prefix` (with `session_name = wid.cloud_id`).
     - **External (free) workers**: all other online workers (e.g. `external-gpu-1:gpu0`) watching any of the configured queues.
2. **Free-Worker Grace Period (`free_worker_grace_seconds`, default `60s`, plus `min_queue_wait_seconds`, default `15s`)**:
   - If a task is queued in queue `Q`:
     - Check whether any **external online worker** watching `Q` is currently **idle** (`worker.task is None`).
     - If an idle external worker exists for `Q` and the oldest queued entry in `Q` has waited `< free_worker_grace_seconds`, **DO NOT spin up a paid Colab VM** — wait for the free worker to claim it!
     - Even without an idle external worker, wait at least `min_queue_wait_seconds` (configurable, default `15s`) to avoid thrashing on tasks claimed in the same second.
     - Also subtract currently-booting Colab workers (`booting_sessions` within `boot_grace_seconds`, default `300s`) and currently-idle (non-draining) managed workers from required scale-up count so we NEVER over-provision!
3. **Capacity Limits & Scale-Up**:
   - Respects `max_workers` (default `2`, counting active managed Colab sessions + booting sessions, NOT counting external free workers or unmanaged Colab sessions).
   - Respects `max_account_l4` (default `2`, counting ALL active `Hardware: L4` sessions on the Colab account, including unmanaged sessions!).
   - Respects `spin_up_cooldown_seconds` (default `30s`) and per-lane exponential backoff when that lane's tiers all fail allocation (for example `503` / `TooManyAssignmentsError`). The cap is `max_alloc_backoff_seconds` (default `120s`). A cooled or failed lane does not block a different lane in the same tick. Transient TLS errors use the base cooldown and do not increase the failure count.
   - All spun-up Colab workers listen to ALL configured queues in priority order (`--queue colab-p0 colab-p1 colab-p2`), maximizing in-place runtime reuse without wasting boot time!
4. **Idle Scale-Down (`idle_timeout_minutes`, default `15.0`)**:
   - Tracks `idle_since` per managed session whenever the corresponding ClearML worker has `task is None`.
   - Resets `idle_since` immediately when `worker.task is not None`.
   - When `now - idle_since >= idle_timeout_minutes * 60` AND there are no waiting tasks in watched queues (or managed idle workers exceed pending tasks), calls `driver.spin_down_worker(session_name)`.
5. **15h Graceful Drain (`max_worker_age_hours`, default `15.0`)**:
   - Colab Pro+ runtimes have a ~24h wall-clock limit; draining at 15h leaves a 9h buffer for a 6-8h run to finish and upload.
   - Tracks session creation time (persisted in a small local JSON state file under `state_dir`, e.g. `/var/lib/clearml-colab-autoscaler/state.json`, with fallback to `first_seen_at` on recovery).
   - Once a managed session reaches `age >= max_worker_age_hours`:
     - Marks it **draining**.
     - NEVER hard-kills a running task!
     - Does NOT count draining workers as available idle capacity for new queued tasks.
     - As soon as `worker.task is None`, IMMEDIATELY calls `driver.spin_down_worker(session_name)` (bypassing `idle_timeout_minutes`) so a fresh worker can replace it cleanly.
     - Shutdown race guard: a verified stop records the dead worker id in `recently_stopped_workers` for 90 seconds. If that worker had just dequeued a task into `in_progress`, the scaler stops it with `force=True`, resets it (`force=True, clear_all=False`), restores its `org_pip`, and requeues it to its original queue — the task surfaces as `RECOVER_ORPHAN_TASK` instead of becoming a zombie. Entries expire after the window, and tasks belonging to an in-flight migration are never touched.
6. **Optional Safe Preemption (`enable_preemption`, default `False`)**:
   - Only activates when ALL conditions hold:
     1. `enable_preemption` is `True`.
     2. A task in `high_priority_queues` (default `["colab-p0"]`) has waited `>= preemption_wait_seconds` (default `120s`).
     3. Managed pool is at `max_workers` and no managed/external worker is idle for that queue.
     4. A managed worker is running a task whose queue is in `preemptible_queues` (default `["colab-p2"]`) AND whose task `tags` explicitly contain `preemptible_tag` (default `"preemptible"`).
   - Preemption sequence:
     1. `api_client.tasks.stop(task=task_id, status_reason="Preempted by higher-priority queue")`
     2. `api_client.tasks.reset(task=task_id, clear_all=False, delete_external_artifacts=False, delete_output_models=False)`
     3. `api_client.tasks.enqueue(task=task_id, queue_name=original_queue)`
   - Tasks WITHOUT the explicit `preemptible` tag are NEVER preempted.
7. **Orphan / Dead-Agent Recovery**:
   - If a managed Colab session exists in `colab sessions` for `> boot_grace_seconds` (`300s`) and is NOT registered as an online ClearML worker, stops it cleanly via `driver.spin_down_worker(session_name)` so zombie VMs never burn CU silently!
   - Conversely, if a managed session disappears from `colab sessions` (exit 0), cleans up its keepalive thread and local state.

### 2.5 Configuration & CLI (`src/clearml_colab_autoscaler/config.py`, `cli.py`)
- Clean `dataclasses` + `PyYAML` config loader supporting:
  - YAML config file (`--config /path/to/config.yaml`)
  - Environment variable overrides (`COLAB_SCALER_*` + standard `CLEARML_*` vars)
- CLI entry point `clearml-colab-autoscaler`:
  - `--config <path>`
  - `--dry-run`: executes full decision logic (queries ClearML + `colab sessions`), logs exact actions it WOULD take (`WOULD_SPIN_UP`, `WOULD_SPIN_DOWN`, `WOULD_PREEMPT`, `WAIT_FREE_WORKER`), without creating/stopping any Colab VMs or preempting any tasks!
  - `--once`: runs a single reconcile tick and exits cleanly (ideal for smoke testing & CI).
  - `--poll-interval <seconds>` (default `15`).
  - Clean `SIGINT`/`SIGTERM` handling: shuts down keepalive threads cleanly WITHOUT stopping active Colab sessions on container restart (so host upgrades or container restarts do NOT kill running training jobs!).

## 3. Repository Layout

```text
clearml-colab-autoscaler/
├── mkdocs.yml                  # Material docs site, built with --strict in CI
├── docs/
│   ├── index.md, getting-started/, guides/, reference/
│   ├── assets/                 # cli-quickstart.svg, monitor-dashboard.svg
│   └── architecture.md
├── examples/
│   ├── quickstart_gpu/         # submit.py + train.py with MigrationHelper
│   ├── tpu_v5e_torch/          # in-process TorchTPU on tpu-p1
│   ├── cloud_driver_plugin/    # ColabDriver.from_scaler_config
│   └── docker-compose-stack/   # sidecar, Prometheus, multi-account config
├── scripts/
│   ├── healthcheck.py          # image HEALTHCHECK for /healthz
│   └── gen_config_docs.py      # regenerates docs/reference/configuration.md
├── README.md
├── LICENSE                       # MIT
├── .gitignore
├── .dockerignore
├── Dockerfile                    # Prebuilt image: uv base + google-colab-cli + package
├── pyproject.toml                # uv + hatchling, Python >=3.10; dev and docs groups
├── config.example.yaml           # Complete documented config template (zero secrets)
├── .github/
│   └── workflows/
│       ├── ci-docker.yml         # Test on Python 3.10-3.13, then publish to GHCR
│       ├── docs.yml             # mkdocs build --strict, then GitHub Pages
│       └── release.yml          # Tag-driven release
├── deploy/
│   └── compose.colab-scaler.yaml # Pull-only snippet for an existing ClearML stack
├── src/
│   └── clearml_colab_autoscaler/
│       ├── __init__.py
│       ├── __init__.py          # exports declare_datasets, ensure_datasets, MigrationHelper
│       ├── config.py            # ScalerConfig: YAML + COLAB_SCALER_* overrides
│       ├── redact.py            # secret, token, and webhook URL redaction
│       ├── colab_cli.py         # google-colab-cli wrapper and session parser
│       ├── auth.py              # zero-gcloud `auth login` (OAuth2 PKCE)
│       ├── keepalive.py         # rotating Jupyter kernel heartbeat
│       ├── monitor.py           # ClearML pool monitor task and diagnostics
│       ├── observability.py     # /healthz and Prometheus /metrics
│       ├── webhooks.py          # Webhook alerts
│       ├── migration.py         # task-side MigrationHelper
│       ├── dataset_cache.py     # DatasetCache, declare_datasets, ensure_datasets
│       ├── prefetch.py          # clearml-colab-prefetch daemon
│       ├── doctor.py            # doctor and status commands
│       ├── common.py            # ScalerAction and helpers shared by the scaler modules
│       ├── state.py              # ScalerState
│       ├── recovery.py           # OrphanRecoveryMixin
│       ├── upgrade.py            # UpgradeMixin
│       ├── spinup.py             # AsyncSpinUpMixin
│       ├── usage.py              # UsageMixin: combined pool usage
│       ├── driver.py             # Official ColabDriver(CloudDriver)
│       ├── bootstrap.py          # clearml.conf and bootstrap script rendering
│       ├── orphan_watch.py       # OrphanWatchMixin
│       └── cli.py                # run, auth, init-queues, doctor, status
└── tests/
    ├── test_redact.py
    ├── test_colab_cli.py
    ├── test_driver.py
    ├── test_keepalive.py
    └── test_scaler.py
```

## 4. Image and Compose Deployment

The Docker host must not install Python, `uv`, or `google-colab-cli`, and must not build the image itself.

`Dockerfile` starts from `ghcr.io/astral-sh/uv:python3.12-bookworm-slim`, installs `google-colab-cli` with `uv tool install`, copies `pyproject.toml`, `README.md`, and `src`, then runs `uv sync --no-dev --no-editable`. It sets `COLAB_SCALER_METRICS_PORT=9108` and `COLAB_SCALER_METRICS_BIND=127.0.0.1`, so the `HEALTHCHECK` probes `/healthz` on loopback out of the box and no port is reachable from outside the container unless `COLAB_SCALER_METRICS_BIND=0.0.0.0` is set for a sibling Prometheus. The image entrypoint is `clearml-colab-autoscaler` with default arguments `--config /config/config.yaml`. OCI labels point at `https://github.com/rxho/clearml-colab-autoscaler`.

`.github/workflows/ci-docker.yml` runs tests on every push and pull request. Pushes to `main` and `v*` tags also build and push `linux/amd64` and `linux/arm64` to `ghcr.io/rxho/clearml-colab-autoscaler`. `main` publishes `latest` and `sha-<short>`. A `v*` tag publishes the corresponding semver tags.

`deploy/compose.colab-scaler.yaml` only pulls that image. Paste the service into an existing ClearML `compose.yaml` and reuse its `backend` network. Optional `depends_on: [apiserver]` can wait for the API. Mounts are limited to:

- `./config/colab-autoscaler.yaml:/config/config.yaml:ro`
- `./config/gcloud:/root/.config/gcloud:ro` (only `application_default_credentials.json`)
- `./data/colab-cli:/root/.config/colab-cli` (Colab CLI session state)
- `./data/colab-autoscaler:/var/lib/clearml-colab-autoscaler` (scaler state)

There is no source mount, no uv cache, and no startup install script. The scaler still talks to LAN `http://apiserver:8008` while Colab VMs receive the public `worker_*` HTTPS URLs. `restart: unless-stopped` and `stop_grace_period: 30s` keep signal handling intact. Pull `ghcr.io/rxho/clearml-colab-autoscaler:latest` directly; no registry login is required for the public image.

Queue demand is matched only against idle or booting workers that listen to that queue. `tier_queues` is resolved after `colab new` returns the assigned tier, so a fallback T4 cannot watch a larger lane. A tier idle timeout of `0` keeps that GPU warm until `max_worker_age_hours`. GPU upgrade is off unless `enable_gpu_upgrade` is set. It acquires the target runtime first, stops the source with `Upgrading GPU tier`, then clones only once the task reports `stopped` AND the source worker has released it — `upgrade_stop_grace_seconds` (default `240`) bounds that wait so a final checkpoint upload completes. The clone is restored to the source task's original pip requirements (`org_pip`): workers with `system_site_packages` otherwise hand the clone hundreds of resolved agent packages instead of the user's declarations. The parent's captured artifacts are logged, and a parent without artifacts is called out in a warning. A completed source task is not cloned. Training code can use `MigrationHelper` to honor the stop signal and publish `latest_checkpoint` for the parent chain; it registers ClearML's abort callback (`MigrationHelper(abort_timeout_seconds=180)` by default) so the agent's background thread waits for the final upload instead of killing the process immediately.

## Observability and cost governance

Every `monitor_interval_seconds` (default `300`) the scaler queries `colab usage` for the compute-unit balance and burn rate, then a `PoolMonitor` publishes one snapshot to a long-lived ClearML monitor task (`monitor_project` / `monitor_task_name`). It never calls `Task.init()`: the monitor task is found or created over the raw API (`projects.get_all/create`, `tasks.get_all/create/started`), scalars and log records go through `events.add_batch`, and a failed upload (for example a hand-deleted task) just clears the cached id so the task is rebuilt next round. One `tasks.get_all(id=[...], only_fields=["id","name","last_metrics"])` call reads every busy worker's GPU utilization, power draw, memory, and temperature from the `:monitor:gpu` metric bucket.

Published curves: balance (CU), usage rate split into total vs idle burn (`tier_cu_per_hour` over idle managed tiers), hours remaining, slot utilization plus average GPU utilization and power as % of TDP (`tier_tdp_watts`, per-tier; a `2080ti` worker id falls back to 250 W), worker counts by class and queue backlog, the longest continuously idle keep-warm session, and per-worker GPU utilization/power series.

Three diagnostics are raised as Python WARNINGs, `log` events on the monitor task, and `telemetry.alerts` in `state.json` — they never stop a session: `WARM_GPU_IDLE_SCHEDULING_FAULT` (a keep-warm GPU idle past `warm_idle_alert_minutes` while its queues hold pending work), `WARM_GPU_IDLE_DEMAND_DROUGHT` (idle with every listened queue empty, so it burns `idle_burn` CU/hr), and `GPU_UNDERUTILIZED` (a busy worker below `underutil_gpu_pct` utilization and, when a TDP reference exists, below `underutil_power_pct` for at least `underutil_alert_minutes`; the tracker resets as soon as load recovers).

Cost fuses read the last known balance: `min_cu_balance > 0` blocks every new allocation below the floor with `SKIP_LOW_BALANCE`; `high_tier_min_cu_balance > 0` filters only `G4`/`A100`/`H100` from that allocation's tier list, so `L4`/`T4` keep serving. A transient `colab usage` failure is a warning and never interrupts scheduling.

## 5. Verification

Contributors can check the project locally. Tests mock `colab` and the ClearML API, so they do not create or stop a live runtime.

1. `uv sync` installs cleanly with zero errors on Python 3.10 through 3.13.
2. `CUDA_VISIBLE_DEVICES='' uv run pytest -v` passes the unit tests, explicitly covering:
   - `isinstance(driver, CloudDriver)` and all 5 abstract methods + `from_config` + `WorkerId` regex compatibility.
   - `L4 -> G4 -> T4` tier fallback on `503` / `TooManyAssignmentsError`.
   - Account-wide L4 cap (`max_account_l4=2`) counting unmanaged sibling sessions (`manual-l4`) and skipping `L4` when capped.
   - Ironclad prefix guard: `spin_down_worker("manual-l4")` raises `ValueError` and NEVER calls `colab stop`.
   - Orphan cleanup on bootstrap failure (`colab new` succeeds, `exec` bootstrap fails -> immediate `colab stop` + verify).
   - Free-worker grace period: task waiting `< 60s` with idle external worker (`external-gpu-1:gpu0`) does NOT spin up Colab; task waiting `>= 60s` (or when external worker is busy) DOES spin up Colab.
   - Priority queues (`colab-p0`, `colab-p1`, `colab-p2`) passed in exact order to `clearml-agent daemon --queue`.
   - Idle scale-down after `idle_timeout_minutes` + `colab sessions` verification (including retry once if still listed).
   - 16h graceful drain: running task is NOT killed; worker stops immediately once idle.
   - Safe preemption: `p2` task WITH `preemptible` tag is stopped/reset(`delete_external_artifacts=False`)/re-enqueued when `p0` waits > grace at `max_workers`; `p2` task WITHOUT `preemptible` tag is NEVER preempted.
   - Keepalive deadlock-proof timeout invariant (`os_timeout > exec_timeout > rotate_sec + tick_sec`), startup recovery of existing `cml-colab-*` sessions, and transient `colab sessions` error resilience.
   - Token & secret redaction (`proxy-token=...`, `secret_key`, `git_pass`).
   - `--dry-run --once` CLI path executes cleanly without side effects.
3. `uv run ruff check src tests` passes with 0 warnings or errors.
4. Do not run `colab new` or `colab stop` against a live account while developing. Keep `CUDA_VISIBLE_DEVICES` empty when running the test suite so it does not claim a local GPU.

## Declarative dataset hydration (v0.4.0)

Tasks declare datasets once with `declare_datasets(task, specs)`, which validates keys (`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`), allows only `http(s)` URLs, and publishes a clean YAML `datasets` configuration object. At runtime the training script calls `ensure_datasets(task)` and receives `{key: mount_path}` with every dataset in place.

Lookup priority per key: (1) an explicit `local_map` entry, (2) auto-discovery in `local_search_dirs`, (3) a managed cache hit under `<cache_root>/ready/<key>` — each symlinked into place with zero HTTP requests and zero disk copies; (4) only then a download under a per-key `flock`, coalesced with any concurrent prefetch. Managed LRU eviction never touches paths referenced by `local_map` or `local_search_dirs`, skips keys with live pins (`pins/<key>.<pid>.pin`, dead PIDs are garbage-collected), actively held locks, and `protected_keys` (the datasets declared by the worker's currently running task).

Before any download a hard disk-waterline guard checks `shutil.disk_usage(cache_root)`: `free >= max(min_free_gb GiB, total * min_free_pct / 100) + estimated`. The background prefetcher (`mode="prefetch"`, defaults 25 GB / 15%) logs `SKIP_PREFETCH_LOW_DISK` and downloads nothing; foreground `ensure_datasets` (`mode="hydrate"`, defaults 5 GB / 5%) raises `InsufficientDiskSpaceError` instead of dying with `ENOSPC`.

Downloads are parallel: `aria2c` when available, otherwise a stdlib HTTP range downloader that probes with `GET Range: bytes=0-0` (presigned GET URLs often 403 on `HEAD`), fetches disjoint byte ranges concurrently into a preallocated file when the server returns 206 and the file is at least 8 MiB, and streams the reused 200 body otherwise. Archives land in `<cache_root>/staging/`, are extracted with tar-slip/zip-slip member validation (absolute paths, `..`, escaping links rejected; tar uses `filter="data"`), deleted immediately after extraction, sha256-verified when declared, and only then atomically promoted into `ready/`. Fingerprints hash the normalized URL (query and fragment stripped), so refreshed presigned URLs hit the cache with zero re-download, and presigned tokens never appear in logs or `.ready.json`.

The optional background daemon (`data_cache.enable_prefetch`, default off; CLI `clearml-colab-prefetch`) watches the worker's queues, reads pending tasks' `datasets` configs up to `lookahead` entries, and hydrates them while the current job still runs. It is launched by the VM bootstrap as a non-fatal companion process and receives `CLEARML_DATA_CACHE_ROOT`, `CLEARML_DATA_MOUNT_ROOT`, and optional local-map/search-dir env vars so every task inherits identical cache settings.

## Native TPU queues and artifact-preserving orphan recovery (v0.5.0)

TPU tiers (`V5E1`, `V6E1`) are first-class: a queue whose `queue_tier_fallback` names TPU tiers is validated to never mix GPU tiers, `tier_queues` entries are checked against the same family rule, and GPU upgrade paths reject cross-family tiers. `colab new --tpu <tier>` provisions the runtime (`--high-mem` is never sent to TPUs), the worker id uses `tpu_resource_name` (e.g. `cml-colab:tpu:V5E1:cml-colab-v5e1-abc123`), and the agent launches with `--cpu-only` plus `PJRT_DEVICE=TPU` since the VM has no CUDA device. `max_account_tpu` caps account-wide TPU concurrency including unmanaged sibling sessions, TPU lanes back off independently of GPU lanes, preemption never crosses the accelerator family, and the monitor skips NVML-based TDP/underutilization logic for TPUs while still accounting their idle burn via `tier_cu_per_hour`.

Orphan recovery is artifact-preserving. Besides the shutdown race (a stopped worker's just-dequeued task), a sudden Colab eviction now also flows through `SESSION_GONE`: the vanished session's worker id is registered and its `in_progress` task is recovered in the same tick. The recovery mode (`orphan_recovery_mode`) decides between cloning and an in-place reset: `clone_if_progress` (default) stops the parent and clones (`tasks.clone(task=old_id, new_task_parent=old_id)`, `org_pip` restored, clone enqueued on the original queue) whenever the task has uploaded artifacts or `last_iteration > 0`, so Fileserver checkpoints and plots stay attached to the untouched parent; `always_clone` always clones; `reset` keeps the lightweight stop-reset-requeue path. Recovered task ids are remembered in `state.recovered_orphans` for 24 hours, making repeated ticks idempotent across scaler restarts.

## Non-blocking per-lane spin-up (v0.5.1)

`async_spin_up` defaults to `true`. The scaler starts at most one daemon allocation
thread per lane and reserves a worker slot while it is in flight, so a slow GPU
allocation does not delay an independent TPU lane, scale-down, orphan recovery,
or telemetry. Background threads only call `spin_up_worker` and publish immutable
results; the main reconcile thread applies session metadata, booting records, and
lane backoff when it reaps those results on a later tick. Driver metadata is kept
per session under a lock to prevent cross-lane contamination.

`--once` explicitly uses synchronous allocation so a one-shot invocation finishes
before it exits. Shutdown stops keepalive threads but does not wait for or kill an
in-flight Colab allocation; the next startup reconciles any resulting session.

## Log forwarding and post-create orphan cleanup (v0.5.1)

With `monitor_forward_logs` enabled (the default), a bounded thread-safe handler
buffers redacted warnings, errors, and key lifecycle events. Each reconcile tick
flushes them as ClearML log events to the persistent `DevOps / Colab Pool Monitor`
task, including ticks aborted by transient session-listing errors. Noisy tick
messages and monitor self-logs are excluded to prevent feedback loops. Shutdown
flushes pending records and detaches the handler.

If `colab new` fails after an endpoint was assigned but before the CLI persisted
its name, the driver compares endpoint IDs from before and after the call. It
stops only an exact newly named session, or unassigns only a brand-new unnamed
`[?]` endpoint with the exact requested tier. Pre-existing endpoints, other
names, and other accelerator tiers are never touched. Cleanup errors are logged
without masking the original allocation failure.

## Create timeouts and delayed orphan watches (v0.5.2)

`create_request_timeout_seconds` defaults to 300 seconds and supplies
`COLAB_CLI_REQUEST_TIMEOUT` when the operator has not explicitly set it. Allocation
timeout messages use the normal multi-tier fallback path. After a failed create
with no immediately visible orphan, `orphan_cleanup_delay_seconds` keeps a
short-lived endpoint watch (60 seconds by default). Each regular reconcile tick
reuses its session snapshot to clean late-arriving exact-name or unnamed `[?]`
orphans of the requested tier. A same-tier in-flight allocation pauses the watch;
failed cleanup is retried until expiry, and concurrent watch registration is
preserved. No additional session polling, sleeps, or threads are introduced.

## Multi-account pool (v0.6.0)

`colab.accounts` configures extra Google accounts. Each entry becomes an
`_AccountSlot` holding its own `ColabCLI` (ADC file via `GOOGLE_APPLICATION_CREDENTIALS`
and an isolated CLI session store via `--config`). A single `ColabPoolScaler`
still owns queue demand and `max_workers`, so accounts never race each other into
double spin-ups; the driver only chooses which account serves an allocation.

Allocation order per tier comes from `account_selection_policy`. An account whose
`create_session` failed for that tier is cooled down for
`account_tier_cooldown_seconds`, which demotes it behind fresh accounts while
keeping it as a last-resort fallback. The driver skips an account whose balance
is below `min_cu_balance` (or `high_tier_min_cu_balance` for expensive tiers),
whose per-account L4 or TPU cap is reached, or whose session listing failed. In
multi-account mode a transient error on one account moves to the next account;
in single-account mode it still aborts the attempt. A session is bound to its
account before bootstrap, and `spin_down_worker`, keepalive, `_verify_stopped`,
and orphan cleanup all resolve the CLI through that binding. Delayed orphan
watches only act on sessions reported by the account that registered them.

`list_all_sessions()` raises when any account cannot be listed, so a failed
account is never mistaken for an empty one. Usage is summed across accounts for
the pool-wide balance and also reported per account (`acct:<name>` series in the
monitor task). The low-balance guard only blocks a multi-account pool when no
account can pay. Session-to-account bindings persist in the state file and are
restored on restart. With no `colab.accounts`, the driver runs exactly one
`default` slot and keeps the previous code paths.

## Ghost-worker recovery and the CLI (v0.7.0)

Orphan recovery runs from one routine with two entry points. The shutdown-race
path handles tasks last seen on a worker the scaler just stopped; while ClearML
still lists that worker online the recovery is deferred, because the agent inside
the terminating VM can take one more queue poll and strand a freshly enqueued
task. The ghost path scans `in_progress` tasks bound to a managed worker that is
absent from both `colab sessions` and ClearML, starts a grace clock per task, and
recovers it once `ghost_worker_grace_seconds` have passed. External workers and
live managed workers are never touched. Every recovery is recorded against the
task's lineage, and a lineage that reached `max_orphan_recoveries` is left alone
with an `ORPHAN_RECOVERY_CAP_REACHED` warning. The ghost scan runs at the end of
a tick, at most every 30 seconds, and never in a tick that already queried after
a stop, since a result fetched before a stop could miss that final dequeue.

The command line accepts the subcommands `run`, `auth login`, `init-queues`,
`doctor`, and `status`. A flag-only invocation is parsed as `run`, so existing
deployments are unaffected. `auth login` performs the OAuth2 PKCE flow itself and
reads the OAuth client from the `google-colab-cli` installation; `doctor` and
`status` only read state.

## Module split, metrics, and alerts (v0.8.0)

`ColabPoolScaler` keeps the tick and the allocation decisions; everything else
lives in a module it inherits from. `state.py` holds `ScalerState`, the
persisted record of sessions, booting, migrations, and recovered orphans.
`recovery.py` holds the shutdown-race and ghost-worker recovery, `upgrade.py`
the tier-up migration state machine, and `spinup.py` the non-blocking per-lane
spin-up bookkeeping. `usage.py` combines the per-account compute-unit readings
and refuses to publish a total while an enabled account's reading is missing. `common.py` holds `ScalerAction` and the small helpers
these modules share. `scaler.py` re-exports the old names, so existing imports
keep working. `ColabDriver` is split the same way: `bootstrap.py` renders
`clearml.conf` and the bootstrap script, `orphan_watch.py` owns the delayed
orphan sweep. Each mixin types `self` as the concrete class and declares
nothing of its own, so the methods only run on scaler or driver instances.

`observability.py` runs a `ThreadingHTTPServer` on the standard library. A
`MetricsStore` keeps the last tick's snapshot and cumulative counters under one
lock; the tick publishes to it after every pass, including the aborted ones,
which only flip the health flags. `/healthz` is `200` during the startup grace
period and while ClearML is reachable and the last tick is younger than
`health_stale_seconds`. `/metrics` renders the Prometheus text format with
escaped label values. Nothing is scraped from ClearML: every number comes from
what the tick already fetched.

`webhooks.py` forwards what one tick produced. A `WebhookAlerter` keeps one
timestamp per `(event, subject)`, builds the payload for the configured format,
and posts it with `urllib`. It never raises into the reconcile loop: a failed
delivery is a warning whose message has passed through `redact`. The webhook
URL is registered as a secret and every log line shows only its origin.

The keepalive now classifies a disconnect by the error text. The first
transient failure of a session is a warning, further ones are debug, and a
recovered session is an info line.

## Flagship docs and examples (v0.9.0)

The README is a landing page: value proposition, badges, the architecture
diagram, a comparison table, a five-minute quickstart, and one snippet per
capability that links to the full guide. The deep dives moved to the MkDocs
Material site under `docs/`, published to GitHub Pages by `.github/workflows/docs.yml`
once the repository variable `ENABLE_GITHUB_PAGES` is `true`. Until then the
workflow only runs `mkdocs build --strict`, so `main` stays green.

`docs/reference/configuration.md` is not written by hand: `scripts/gen_config_docs.py`
renders every YAML key, type, default, and `COLAB_SCALER_*` override from the
dataclass, and `tests/test_docs.py` fails when the page and `config.py`
disagree. The same test parses every `examples/**/*.py` with `ast` and every
`docs/assets/*.svg` as XML.

The two visuals in `docs/assets/` are hand-built SVG with no external fonts or
links, each under 30 KB. The terminal card shows `doctor` and `status` with
scrubbed hosts; the dashboard card shows the balance trajectories, worker GPU
utilization and power, and the annotated upgrade transition that the monitor
task and `/metrics` expose.

`examples/` holds four runnable directories, linted with the same `ruff` config
as the source. `quickstart_gpu` submits a `migratable` task whose training loop
restores the parent checkpoint; `tpu_v5e_torch` trains in-process on a Colab
TPU v5e, since importing `torch` takes the exclusive chip lock;
`cloud_driver_plugin` builds `ColabDriver` from the scaler config and shows the
prefix guard; `docker-compose-stack` is the sidecar with Prometheus, a
multi-account config, and a Cloudflare Tunnel ingress.
