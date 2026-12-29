# Architecture

`clearml-colab-autoscaler` has two parts: `ColabDriver`, a ClearML
[`CloudDriver`](https://github.com/clearml/clearml) that allocates Google Colab
runtimes through `google-colab-cli`, and `ColabPoolScaler`, a sidecar process
that watches ClearML queues and starts and stops those runtimes on demand.
Worker ids follow ClearML's pattern:

```text
{workers_prefix}:{resource_name}:{tier}:{session_name}
cml-colab:gpu:L4:cml-colab-l4-a1b2c3
```

For deployment steps see the [Quickstart](getting-started/quickstart.md); each
subsystem has its own page under [Guides](guides/index.md).

## Topology

The scaler and the runtimes sit on different networks and never talk to each
other directly. Everything goes through ClearML.

| Plane | Where | What it does |
| --- | --- | --- |
| Control | Sidecar on the LAN, next to ClearML | Reads queues and workers from the ClearML API, calls `google-colab-cli` with ADC credentials, keeps state in `state_dir` |
| Data | Colab VMs on the public internet | Run `clearml-agent` against the three `worker_*_server` hosts, upload artifacts to the files server |

The control plane dials the LAN hosts (`api_server`, `web_server`,
`files_server`). A VM cannot resolve those names, so the bootstrap writes the
public `worker_api_server`, `worker_web_server`, and `worker_files_server`
into its `clearml.conf`. Each falls back to its LAN counterpart when left
empty; the [Quickstart](getting-started/quickstart.md) shows a reverse proxy
setup for them.

Resident workers (a workstation with a GPU, or any agent outside Colab) use
the same ClearML queues and cost nothing extra. The scaler counts them when it
decides whether a Colab runtime is worth starting, and never manages them.

## One tick

`ColabPoolScaler.tick()` runs every `poll_interval_seconds` and returns the
actions it took. In order:

1. **Snapshot Colab.** `driver.list_all_sessions()` lists the sessions of every
   configured account. A transient listing error aborts the tick: without a
   true picture of the fleet the scaler could scale down a session that is
   still running.
2. **Collect finished work.** Background allocations that have completed are
   reaped, and `OrphanWatchMixin` sweeps endpoints that appeared late after a
   timed-out `colab new`. A keepalive thread is attached to each live managed
   session.
3. **Snapshot ClearML.** Workers and queues are read from the API and split
   into managed (prefix match) and external. A failed query aborts the tick
   and marks the pool unhealthy on `/healthz`.
4. **Recover orphans.** `OrphanRecoveryMixin` handles tasks whose worker was
   just stopped and tasks bound to a worker that vanished from both Colab and
   ClearML.
5. **Upgrade and scale down.** `UpgradeMixin` advances in-flight GPU upgrades;
   sessions that are idle past their tier timeout or past `max_worker_age_hours`
   are stopped, once they have no task.
6. **Meet demand.** For each queue with work that no free worker covers, the
   scaler applies the per-lane backoff and the CU balance fuses, then launches
   an allocation through `AsyncSpinUpMixin`. When `enable_preemption` is on, a
   tagged task on a preemptible queue may be reset to free a worker for a
   high-priority queue.
7. **Sweep ghosts.** Tasks whose managed worker disappeared are recovered after
   `ghost_worker_grace_seconds`, at most every 30 seconds.
8. **Report.** Every `monitor_interval_seconds`, `UsageMixin` collects the CU
   usage of all accounts and the monitor task publishes its plots and alerts.
9. **Publish.** `MetricsStore` updates `/healthz` and `/metrics`, and the
   webhook alerter forwards this tick's events.

Each guide explains its step in depth: [Multi-account pool](guides/multi-account.md)
for allocation and failover, [GPU upgrade](guides/gpu-upgrade.md) for step 5,
[Observability](guides/observability.md) for steps 8 and 9.

## Safety invariants

- **Prefix isolation.** `spin_down_worker` refuses any session id that does not
  start with `session_prefix`. Sessions the scaler did not create, such as a
  notebook opened by hand, are never stopped.
- **No short timeout on allocation.** `colab new` runs with
  `COLAB_CLI_ASSIGN_RETRIES=0` and `create_request_timeout_seconds` (default
  300), because a cold TPU assignment is slow. When a request does time out,
  the scaler keeps watching for the endpoint and cleans it up.
- **GPU and TPU queues never mix.** A pool uses one accelerator family, and
  `validate()` rejects a config that mixes them in a pool, in an `extra_queues`
  entry, or in an upgrade path. A worker's queue list comes from its pool, so
  a T4 never listens to a queue meant for a larger GPU. A TPU runtime runs
  `clearml-agent --cpu-only` with `PJRT_DEVICE=TPU`.
- **Recovery keeps artifacts.** A task with iterations or artifacts is cloned,
  with its original `org_pip` requirements, instead of being reset. Recovery
  along one lineage stops at `max_orphan_recoveries`.
- **One redaction path.** Subprocess output, forwarded log lines, and webhook
  messages all pass through `redact()`. Secrets and the webhook URL are
  registered at load time.
- **Partial usage is not a total.** If one account's usage call fails, its
  recent reading is carried forward; if none exists, no combined balance is
  published and the fuses and `BALANCE_LOW` leave the last known total alone.
- **Stopping the scaler stops nothing else.** `SIGINT` and `SIGTERM` end the
  keepalive threads and the HTTP server; running Colab sessions and their
  tasks are untouched and picked up again on the next start.

## Module layout

```text
src/clearml_colab_autoscaler/
├── __init__.py          # public API: declare_datasets, ensure_datasets, MigrationHelper
├── cli.py               # run, auth, init-queues, doctor, status
├── config.py            # ScalerConfig: YAML plus COLAB_SCALER_* overrides
├── redact.py            # secret, token, and webhook URL redaction
├── colab_cli.py         # google-colab-cli wrapper and session parser
├── auth.py              # `auth login` without gcloud
├── driver.py            # ColabDriver(CloudDriver): allocate, bootstrap, stop
├── bootstrap.py         # clearml.conf and bootstrap script rendering
├── orphan_watch.py      # delayed cleanup of late [?] endpoints
├── keepalive.py         # rotating Jupyter kernel heartbeat
├── scaler.py            # ColabPoolScaler: the tick
├── common.py            # ScalerAction and shared helpers
├── state.py             # ScalerState, persisted to state.json
├── usage.py             # combined CU usage across accounts
├── spinup.py            # background per-lane allocations
├── policy.py            # pool capacity, CU floors, lane backoff, and preemption
├── upgrade.py           # acquire-first GPU upgrade state machine
├── recovery.py          # orphan and ghost-worker task recovery
├── monitor.py           # ClearML monitor task and diagnostics
├── observability.py     # /healthz and Prometheus /metrics
├── webhooks.py          # cooldown-debounced alert forwarding
├── migration.py         # task-side checkpoint helper for upgrades
├── dataset_cache.py     # DatasetCache, declare_datasets, ensure_datasets
├── prefetch.py          # clearml-colab-prefetch daemon
└── doctor.py            # doctor and status checks
```

`ColabPoolScaler` and `ColabDriver` are assembled from mixins, one file per
concern. The mixins type `self` as the concrete class and hold no state of
their own, so their methods only run on scaler or driver instances.

| Directory | Contents |
| --- | --- |
| `scripts/` | `healthcheck.py`, the image `HEALTHCHECK` probe; `gen_config_docs.py`, which renders the configuration reference from `config.py` |
| `examples/` | A migratable training task, an in-process TPU task, the driver used directly, and a Compose stack with Prometheus |
| `deploy/` | The Compose service definition to paste into a ClearML stack |
| `tests/` | Unit tests for every module. `google-colab-cli` and the ClearML API are mocked; nothing touches a live session |

## Configuration

All settings live in one YAML file with seven sections: `clearml`, `colab`,
`pools`, `scaler`, `data_cache`, `keepalive`, and `bootstrap`. A pool binds
queues to the Colab tiers they may request; without a `pools:` block one
`default` pool watches the `default` queue with `L4` and `T4`. Unknown keys are
rejected rather than ignored, so a typo cannot silently disable a safety.
Every field has a `COLAB_SCALER_<FIELD>` environment override that wins over
the file. The [Configuration reference](reference/configuration.md) lists each
key with its type and default.
