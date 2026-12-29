# Configuration reference

Every key under `clearml:`, `colab:`, `pools:`, `scaler:`, `data_cache:`, `keepalive:`,
and `bootstrap:`. Unknown keys are rejected. This page is generated from
`src/clearml_colab_autoscaler/config.py` by `scripts/gen_config_docs.py`, and a unit
test fails when the two disagree.

## Environment overrides

Every field can be set with `COLAB_SCALER_<FIELD>` in upper case, for example
`COLAB_SCALER_MIN_CU_BALANCE=20`. Lists and mappings take JSON (`COLAB_SCALER_ACCOUNTS`,
`COLAB_SCALER_POOLS`, `COLAB_SCALER_TIER_MIN_CU_BALANCE`); plain lists also accept a
comma-separated string.
An environment value always wins over the YAML file.

`colab.accounts` entries also read from JSON: `[{'name': 'primary', 'credentials_file': '/etc/colab/primary.json'}]`.

## `clearml`

| Key | Type | Default | Env | Description |
| --- | --- | --- | --- | --- |
| `api_server` | str | `'http://apiserver:8008'` | `COLAB_SCALER_API_SERVER` or `CLEARML_API_HOST` | ClearML API host the scaler dials (LAN address). |
| `web_server` | str | `'http://webserver:8080'` | `COLAB_SCALER_WEB_SERVER` or `CLEARML_WEB_HOST` | ClearML web host the scaler dials. |
| `files_server` | str | `'http://fileserver:8081'` | `COLAB_SCALER_FILES_SERVER` or `CLEARML_FILES_HOST` | ClearML files host the scaler dials. |
| `worker_api_server` | str | `''` | `COLAB_SCALER_WORKER_API_SERVER` | Public API host handed to Colab VMs; falls back to `api_server`. |
| `worker_web_server` | str | `''` | `COLAB_SCALER_WORKER_WEB_SERVER` | Public web host handed to Colab VMs; falls back to `web_server`. |
| `worker_files_server` | str | `''` | `COLAB_SCALER_WORKER_FILES_SERVER` | Public files host for Colab VMs; falls back to `files_server`. |
| `access_key` | str | `''` | `COLAB_SCALER_ACCESS_KEY` or `CLEARML_API_ACCESS_KEY` | ClearML API access key. Prefer the env override. |
| `secret_key` | str | `''` | `COLAB_SCALER_SECRET_KEY` or `CLEARML_API_SECRET_KEY` | ClearML API secret key. Prefer the env override. |
| `auth_token` | str | `''` | `COLAB_SCALER_AUTH_TOKEN` or `CLEARML_AUTH_TOKEN` | ClearML auth token, used instead of access/secret when set. |
| `git_user` | str | `''` | `COLAB_SCALER_GIT_USER` | Git username written into the VM's `clearml.conf`. |
| `git_pass` | str | `''` | `COLAB_SCALER_GIT_PASS` | Git password written into the VM's `clearml.conf`. |
| `extra_clearml_conf` | str | `''` | `COLAB_SCALER_EXTRA_CLEARML_CONF` | Verbatim text appended to the VM's `/root/clearml.conf`. |
| `workers_prefix` | str | `'cml-colab'` | `COLAB_SCALER_WORKERS_PREFIX` | Prefix of the ClearML worker ids the scaler owns. |
| `docker_image` | str | `''` | `COLAB_SCALER_DOCKER_IMAGE` | Docker image passed to `clearml-agent`; empty uses the agent default. |
| `tags` | str | `''` | `COLAB_SCALER_TAGS` | Comma-separated task tags the Colab agents accept. |

## `colab`

| Key | Type | Default | Env | Description |
| --- | --- | --- | --- | --- |
| `bin` | str | `'colab'` | `COLAB_SCALER_COLAB_BIN` | `google-colab-cli` executable. |
| `colab_bin` | str | `'colab'` | `COLAB_SCALER_COLAB_BIN` | Alias for `bin`. |
| `auth_mode` | str | `'adc'` | `COLAB_SCALER_AUTH_MODE` | Auth mode passed as `colab --auth=<mode>`. |
| `accounts` | list[account] | `[]` | `COLAB_SCALER_ACCOUNTS` | Optional account list; omit for single-account behavior. See below. |
| `session_prefix` | str | `'cml-colab-'` | `COLAB_SCALER_SESSION_PREFIX` | Session name prefix. `spin_down` refuses anything else. |
| `resource_name` | str | `'gpu'` | `COLAB_SCALER_RESOURCE_NAME` | Worker-id resource label for GPU tiers. |
| `tier_limits` | dict[str, int] | `{}` | `COLAB_SCALER_TIER_LIMITS` | Per-account cap per tier, over every active session of that tier. |
| `high_mem_tiers` | list[str] or comma-separated string | `[]` | `COLAB_SCALER_HIGH_MEM_TIERS` | GPU tiers requested with `--high-mem`. TPU tiers never take it. |
| `max_account_gpu` | int | None | `None` | `COLAB_SCALER_MAX_ACCOUNT_GPU` | Per-account cap on every active GPU session; `None` is no cap. |
| `tpu_resource_name` | str | `'tpu'` | `COLAB_SCALER_TPU_RESOURCE_NAME` | Worker-id resource label for TPU tiers. |
| `max_account_tpu` | int | None | `1` | `COLAB_SCALER_MAX_ACCOUNT_TPU` | Per-account cap on every active TPU session; `None` is no cap. |
| `create_request_timeout_seconds` | float | `300.0` | `COLAB_SCALER_CREATE_REQUEST_TIMEOUT_SECONDS` or `CLEARML_COLAB_CREATE_REQUEST_TIMEOUT` | `COLAB_CLI_REQUEST_TIMEOUT` for `colab new`. |
| `extra_vm_bash_script` | str | `''` | `COLAB_SCALER_EXTRA_VM_BASH_SCRIPT` | Extra bash appended to the bootstrap script. |

### `colab.accounts` entries

| Key | Type and default | Description |
| --- | --- | --- |
| `name` | `str` | Account name; `[A-Za-z0-9][A-Za-z0-9._-]{0,31}`. Required. |
| `credentials_file` | `str = ""` | ADC JSON for this account (exported as the credentials file). |
| `config_path` | `str = ""` | CLI session store; default `state_dir/accounts/<name>/sessions.json`. |
| `auth_mode` | `str = ""` | Per-account auth mode; empty uses `colab.auth_mode`. |
| `tier_limits` | `dict[str, int] = {}` | Merged over `colab.tier_limits` for this account. |
| `max_gpu` | `int | None = None` | Per-account GPU cap; `None` uses `max_account_gpu`. |
| `max_tpu` | `int | None = None` | Per-account TPU cap; `None` uses `max_account_tpu`. |
| `priority` | `int = 0` | Lower is preferred by the `priority` policy. |
| `enabled` | `bool = True` | Disabled accounts are skipped. |

## `pools`

A pool binds a group of queues to the Colab tiers they may request. Without
a `pools:` block one `default` pool exists: queue `default`, tiers `L4` and `T4`.
Pools are served in declaration order, every queue belongs to exactly one pool,
and a pool uses a single accelerator family (GPU or TPU). `extra_queues` lets a
larger-tier pool drain queues of the same family when its workers are idle.

| Key | Type | Default | Env | Description |
| --- | --- | --- | --- | --- |
| `pools` | list[pool] | `[{'name': 'default', 'queues': ['default'], 'tiers': ['L4', 'T4']}]` | `COLAB_SCALER_POOLS` | Pools of queues with their tiers; served in order. See below. |

### `pools` entries

| Key | Type and default | Description |
| --- | --- | --- |
| `name` | `str` | Unique, non-empty, no `:` or `/`. Required. |
| `queues` | `list[str]` | ClearML queues this pool owns, in priority order. Required; a queue has one owner. |
| `tiers` | `list[str]` | Colab tiers tried in order. Required; GPU and TPU tiers never share a pool. |
| `extra_queues` | `list[str] = []` | Queues of the same accelerator family that this pool's workers also drain. |
| `max_workers` | `int | None = None` | Cap on this pool's sessions; `None` leaves only the global cap. |
| `idle_timeout_minutes` | `float | None = None` | `None` uses `scaler.idle_timeout_minutes`; `0` keeps this pool's workers warm. |
| `min_cu_balance` | `float | None = None` | Balance floor for this pool; the strictest of global, pool, and tier applies. |

## `scaler`

| Key | Type | Default | Env | Description |
| --- | --- | --- | --- | --- |
| `max_workers` | int | `2` | `COLAB_SCALER_MAX_WORKERS` | Cap on managed plus booting sessions; external workers do not count. |
| `high_priority_queues` | list[str] or comma-separated string | `[]` | `COLAB_SCALER_HIGH_PRIORITY_QUEUES` | Queues that preempt others; their tasks are never preempted. |
| `preemptible_queues` | list[str] or comma-separated string | `[]` | `COLAB_SCALER_PREEMPTIBLE_QUEUES` | Queues whose tagged tasks may be preempted. |
| `preemptible_tag` | str | `'preemptible'` | `COLAB_SCALER_PREEMPTIBLE_TAG` | Task tag that marks a task preemptible. |
| `enable_preemption` | bool | `False` | `COLAB_SCALER_ENABLE_PREEMPTION` | Enable preemption. Off by default; needs the tag too. |
| `preemption_wait_seconds` | float | `120.0` | `COLAB_SCALER_PREEMPTION_WAIT_SECONDS` | How long a preempted task may finish before it is reset. |
| `free_worker_grace_seconds` | float | `60.0` | `COLAB_SCALER_FREE_WORKER_GRACE_SECONDS` | Wait for an idle external worker before paying for a VM. |
| `min_queue_wait_seconds` | float | `15.0` | `COLAB_SCALER_MIN_QUEUE_WAIT_SECONDS` | Minimum queue wait before a new VM is created. |
| `worker_online_timeout_seconds` | float | `120.0` | `COLAB_SCALER_WORKER_ONLINE_TIMEOUT_SECONDS` | Online while the last report is younger than this. |
| `boot_grace_seconds` | float | `300.0` | `COLAB_SCALER_BOOT_GRACE_SECONDS` | Time a booting session may take before it is considered failed. |
| `spin_up_cooldown_seconds` | float | `30.0` | `COLAB_SCALER_SPIN_UP_COOLDOWN_SECONDS` | Minimum time between two spin-ups of one lane. |
| `max_alloc_backoff_seconds` | float | `120.0` | `COLAB_SCALER_MAX_ALLOC_BACKOFF_SECONDS` | Backoff after a failed allocation; other lanes still run. |
| `idle_timeout_minutes` | float | `15.0` | `COLAB_SCALER_IDLE_TIMEOUT_MINUTES` | Idle time before a worker is stopped; pools may override it. |
| `tier_min_cu_balance` | mapping[str, float] | `{}` | `COLAB_SCALER_TIER_MIN_CU_BALANCE` | Per-tier balance floor; strictest of global, pool, tier wins. |
| `enable_gpu_upgrade` | bool | `False` | `COLAB_SCALER_ENABLE_GPU_UPGRADE` | Enable the acquire-first live GPU upgrade. |
| `upgrade_queue` | str | `'gpu-upgrade'` | `COLAB_SCALER_UPGRADE_QUEUE` | Queue the upgraded clone is enqueued on. |
| `upgrade_tag` | str | `'migratable'` | `COLAB_SCALER_UPGRADE_TAG` | Task tag that makes a running task eligible for an upgrade. |
| `upgrade_from_tiers` | list[str] or comma-separated string | `['T4']` | `COLAB_SCALER_UPGRADE_FROM_TIERS` | Tiers a task is upgraded from. |
| `upgrade_to_tiers` | list[str] or comma-separated string | `['L4']` | `COLAB_SCALER_UPGRADE_TO_TIERS` | Tiers a task is upgraded to. |
| `upgrade_probe_interval_seconds` | float | `900.0` | `COLAB_SCALER_UPGRADE_PROBE_INTERVAL_SECONDS` | Time between upgrade probes. |
| `upgrade_min_runtime_seconds` | float | `120.0` | `COLAB_SCALER_UPGRADE_MIN_RUNTIME_SECONDS` | Minimum runtime before a task is probed. |
| `upgrade_stop_grace_seconds` | float | `240.0` | `COLAB_SCALER_UPGRADE_STOP_GRACE_SECONDS` | Wait for the source to stop and release its worker. |
| `upgrade_verify_seconds` | float | `30.0` | `COLAB_SCALER_UPGRADE_VERIFY_SECONDS` | Wait for the clone to start iterating before release. |
| `max_worker_age_hours` | float | `15.0` | `COLAB_SCALER_MAX_WORKER_AGE_HOURS` | Drain age for managed workers; stopped once idle. |
| `poll_interval_seconds` | float | `15.0` | `COLAB_SCALER_POLL_INTERVAL_SECONDS` | Seconds between reconcile ticks. |
| `enable_monitor` | bool | `True` | `COLAB_SCALER_ENABLE_MONITOR` | Enable the ClearML pool monitor task. |
| `monitor_interval_seconds` | float | `300.0` | `COLAB_SCALER_MONITOR_INTERVAL_SECONDS` | Seconds between monitor reports. |
| `monitor_project` | str | `'DevOps'` | `COLAB_SCALER_MONITOR_PROJECT` | ClearML project of the monitor task. |
| `monitor_task_name` | str | `'Colab Pool Monitor'` | `COLAB_SCALER_MONITOR_TASK_NAME` | Name of the monitor task. |
| `min_cu_balance` | float | `0.0` | `COLAB_SCALER_MIN_CU_BALANCE` | No new VM below this total balance. `0` disables the fuse. |
| `warm_idle_alert_minutes` | float | `15.0` | `COLAB_SCALER_WARM_IDLE_ALERT_MINUTES` | Alert when a warm GPU is idle this long with work queued. |
| `underutil_gpu_pct` | float | `40.0` | `COLAB_SCALER_UNDERUTIL_GPU_PCT` | `GPU_UNDERUTILIZED` threshold on utilization. |
| `underutil_power_pct` | float | `60.0` | `COLAB_SCALER_UNDERUTIL_POWER_PCT` | `GPU_UNDERUTILIZED` threshold on power as % of TDP. |
| `underutil_alert_minutes` | float | `15.0` | `COLAB_SCALER_UNDERUTIL_ALERT_MINUTES` | Minimum time under both thresholds before alerting. |
| `tier_tdp_watts` | mapping[str, float] | `{'T4': 70.0, 'L4': 72.0, 'G4': 300.0, 'A100': 400.0, 'H100': 700.0}` | `COLAB_SCALER_TIER_TDP_WATTS` | TDP per GPU tier, for the power-as-%-of-TDP series. |
| `tier_cu_per_hour` | mapping[str, float] | `{'T4': 1.32, 'L4': 2.73, 'G4': 12.35, 'A100': 12.0, 'H100': 18.0, 'V5E1': 3.43, 'V6E1': 6.0}` | `COLAB_SCALER_TIER_CU_PER_HOUR` | Compute units per hour per tier, for burn estimates. |
| `orphan_recovery_mode` | str | `'clone_if_progress'` | `COLAB_SCALER_ORPHAN_RECOVERY_MODE` | `clone_if_progress`, `always_clone`, or `reset`. |
| `async_spin_up` | bool | `True` | `COLAB_SCALER_ASYNC_SPIN_UP` | Per-lane spin-ups in background threads; `--once` stays synchronous. |
| `account_selection_policy` | str | `'highest_balance'` | `COLAB_SCALER_ACCOUNT_SELECTION_POLICY` | `highest_balance`, `priority`, or `round_robin`. |
| `orphan_cleanup_delay_seconds` | float | `60.0` | `COLAB_SCALER_ORPHAN_CLEANUP_DELAY_SECONDS` or `CLEARML_COLAB_ORPHAN_CLEANUP_DELAY_SECONDS` | How long a `[?]` endpoint is watched after a timeout. |
| `ghost_worker_grace_seconds` | float | `120.0` | `COLAB_SCALER_GHOST_WORKER_GRACE_SECONDS` | Grace before a lost worker's task is recovered. |
| `max_orphan_recoveries` | int | `3` | `COLAB_SCALER_MAX_ORPHAN_RECOVERIES` | Recoveries per lineage before `ORPHAN_RECOVERY_CAP_REACHED`. |
| `metrics_port` | int | `0` | `COLAB_SCALER_METRICS_PORT` | HTTP port for `/healthz` and `/metrics`. `0` disables the server. |
| `metrics_bind` | str | `'127.0.0.1'` | `COLAB_SCALER_METRICS_BIND` | Address the HTTP server binds. |
| `health_stale_seconds` | float | `120.0` | `COLAB_SCALER_HEALTH_STALE_SECONDS` | A tick older than this makes `/healthz` answer 503. |
| `webhook_url` | str | `''` | `COLAB_SCALER_WEBHOOK_URL` | Webhook to send alerts to. A credential: redacted from every log line. |
| `webhook_format` | str | `'generic'` | `COLAB_SCALER_WEBHOOK_FORMAT` | `generic`, `slack`, `discord`, or `feishu`. |
| `webhook_cooldown_seconds` | float | `1800.0` | `COLAB_SCALER_WEBHOOK_COOLDOWN_SECONDS` | Minimum time between two alerts on one event and subject. |
| `webhook_timeout_seconds` | float | `10.0` | `COLAB_SCALER_WEBHOOK_TIMEOUT_SECONDS` | HTTP timeout for one webhook delivery. |
| `monitor_forward_logs` | bool | `True` | `COLAB_SCALER_MONITOR_FORWARD_LOGS` | Forward redacted warnings and events to the monitor console. |
| `state_dir` | str | `'/var/lib/clearml-colab-autoscaler'` | `COLAB_SCALER_STATE_DIR` | Directory for `state.json` and per-account CLI session stores. |

## `data_cache`

| Key | Type | Default | Env | Description |
| --- | --- | --- | --- | --- |
| `enable_prefetch` | bool | `False` | `COLAB_SCALER_ENABLE_DATA_PREFETCH` | Start `clearml-colab-prefetch` on each VM. |
| `cache_root` | str | `'/content/clearml_data_cache'` | `COLAB_SCALER_DATA_CACHE_ROOT` | Download cache root on the worker (`CLEARML_DATA_CACHE_ROOT`). |
| `mount_root` | str | `'/data'` | `COLAB_SCALER_DATA_MOUNT_ROOT` | Where datasets are mounted (`CLEARML_DATA_MOUNT_ROOT`). |
| `min_free_gb` | float | `25.0` | `COLAB_SCALER_DATA_MIN_FREE_GB` | Disk waterline in GiB; downloads stop below it. |
| `min_free_pct` | float | `15.0` | `COLAB_SCALER_DATA_MIN_FREE_PCT` | Disk waterline as a percentage. |
| `max_cache_gb` | float | `0.0` | `COLAB_SCALER_DATA_MAX_CACHE_GB` | Cache size cap for eviction; `0` is unlimited. |
| `connections` | int | `16` | `COLAB_SCALER_DATA_DOWNLOAD_CONNECTIONS` | Parallel connections per download. |
| `poll_interval_seconds` | float | `15.0` | `COLAB_SCALER_DATA_PREFETCH_POLL_INTERVAL_SECONDS` | Prefetch poll interval. |
| `lookahead` | int | `3` | `COLAB_SCALER_DATA_PREFETCH_LOOKAHEAD` | How many upcoming queued tasks are inspected. |
| `package_spec` | str | `'git+https://github.com/rxho/clearml-colab-autoscaler.git'` | `COLAB_SCALER_DATA_PREFETCH_PACKAGE_SPEC` | Where the worker installs `clearml-colab-prefetch` from. |
| `install_aria2` | bool | `True` | `COLAB_SCALER_DATA_INSTALL_ARIA2` | Install `aria2` for parallel range downloads. |
| `local_map` | mapping[str, str] | `{}` | `COLAB_SCALER_DATA_LOCAL_MAP` | Dataset key to an existing directory: symlinked, never downloaded. |
| `local_search_dirs` | list[str] or comma-separated string | `[]` | `COLAB_SCALER_DATA_LOCAL_SEARCH_DIRS` | Directories searched for existing dataset copies by name. |

## `keepalive`

| Key | Type | Default | Env | Description |
| --- | --- | --- | --- | --- |
| `tick_seconds` | float | `20.0` | `COLAB_SCALER_KEEPALIVE_TICK_SECONDS` | Seconds between kernel heartbeats. |
| `rotate_seconds` | float | `90.0` | `COLAB_SCALER_KEEPALIVE_ROTATE_SECONDS` | Rotate the Jupyter kernel after this long. |
| `exec_timeout_seconds` | float | `140.0` | `COLAB_SCALER_KEEPALIVE_EXEC_TIMEOUT_SECONDS` | Timeout of one heartbeat exec; above rotate plus tick. |
| `os_timeout_seconds` | float | `175.0` | `COLAB_SCALER_KEEPALIVE_OS_TIMEOUT_SECONDS` | OS-level timeout; must exceed exec timeout. |
| `max_consecutive_misses` | int | `2` | `COLAB_SCALER_KEEPALIVE_MAX_CONSECUTIVE_MISSES` | Missed heartbeats before the session counts as lost. |

## `bootstrap`

| Key | Type | Default | Env | Description |
| --- | --- | --- | --- | --- |
| `exec_timeout_seconds` | float | `300.0` | `COLAB_SCALER_BOOTSTRAP_EXEC_TIMEOUT_SECONDS` | Timeout for the bootstrap script itself. |
| `os_timeout_seconds` | float | `360.0` | `COLAB_SCALER_BOOTSTRAP_OS_TIMEOUT_SECONDS` | Timeout for the bootstrap process; above the exec timeout. |

