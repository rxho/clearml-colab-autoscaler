# CLI reference

## `clearml-colab-autoscaler`

```text
clearml-colab-autoscaler [--version] {run,auth,init-queues,doctor,status} ...
```

Calling the scaler with only `run` flags is the same as `run`:

```bash
clearml-colab-autoscaler --config config.yaml
clearml-colab-autoscaler run --config config.yaml
```

| Option | Meaning |
| --- | --- |
| `--version` | Print `clearml-colab-autoscaler <version>` and exit |

### `run`

Reconcile the pool until stopped. This is the default command.

| Option | Default | Meaning |
| --- | --- | --- |
| `--config <file>` | required | YAML config path |
| `--dry-run` | off | Log `WOULD_*` decisions; never create, stop, or preempt. Still queries ClearML and `colab sessions` |
| `--once` | off | Run a single tick and exit; spin-ups are synchronous |
| `--poll-interval <seconds>` | `poll_interval_seconds`, else 15 | Seconds between ticks |

The `/healthz` and `/metrics` server and the webhook alerter start only without `--once` and `--dry-run`, and only when `metrics_port` is set.

### `auth login`

Mint a standard `authorized_user` ADC file with an OAuth2 PKCE flow. No `gcloud` involved.

| Option | Default | Meaning |
| --- | --- | --- |
| `--out <file>` | required | Destination ADC JSON path; written with mode `0600` |
| `--force` | off | Allow overwriting an existing file |
| `--colab-bin <path>` | `colab` | Executable used to locate the OAuth client |
| `--oauth-config <file>` | auto-detected | Explicit OAuth client JSON path |
| `--code <code>` | interactive | Authorization code for non-interactive use |
| `--no-verify` | off | Skip the post-login `colab usage` check |

The OAuth client is read from the `google-colab-cli` installation. No client id or secret is embedded in this repository, and tokens are never printed.

### `init-queues`

Create every watched queue that does not exist yet.

| Option | Meaning |
| --- | --- |
| `--config <file>` | YAML config path |
| `--dry-run` | Log `WOULD_CREATE` for each missing queue |

### `doctor`

Pre-flight checks with a PASS / WARN / FAIL table.

| Option | Default | Meaning |
| --- | --- | --- |
| `--config <file>` | required | YAML config path |
| `--json` | off | Print the checks as JSON |
| `--timeout <seconds>` | 10 | Timeout per network check |

| Check | Covers |
| --- | --- |
| `config` | The YAML parses and validates |
| `pools` | Each pool's queues, tiers, and caps |
| `state_dir` | The directory is writable |
| `colab_bin` | The `colab` binary runs |
| `clearml_api`, `clearml_queues` | The API is reachable and every watched queue exists |
| `worker_*_server` | Each is reachable; a host that looks internal is a WARN because Colab VMs cannot dial it |
| one per account | `colab usage` and `colab sessions` for that account's credentials |

Exit code is `1` when any check is FAIL, else `0`.

### `status`

Read-only view of pools, accounts with their limits, sessions, workers, and backlog.

| Option | Default | Meaning |
| --- | --- | --- |
| `--config <file>` | required | YAML config path |
| `--json` | off | Print the snapshot as JSON |
| `--timeout <seconds>` | 10 | Timeout per network call |

Sections: **Pools** (queues, tiers, caps), **Accounts** (balance, limits, sessions), **Sessions** (managed and unmanaged, tier, state, queue), **Workers** (id, managed or external, tier, `BUSY` / `IDLE` / `OFFLINE`), **Backlog**.

## `clearml-colab-prefetch`

Hydrate the datasets of upcoming queued tasks into the local cache. Started by the worker bootstrap when `data_cache.enable_prefetch` is true; it can also run by hand.

```text
clearml-colab-prefetch --queues gpu-low-p0 gpu-low-p1 --worker-id cml-colab:gpu:L4:cml-colab-l4-a1b2
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--queues <q> ...` | none | Queues in priority order |
| `--worker-id <id>` | none | This worker's ClearML worker id |
| `--config-file <file>` | default conf | ClearML conf for the API client |
| `--cache-root`, `--mount-root` | env, else defaults | Override `CLEARML_DATA_CACHE_ROOT` / `CLEARML_DATA_MOUNT_ROOT` |
| `--min-free-gb`, `--min-free-pct` | env | Disk waterline |
| `--max-cache-gb` | 0 | Cache size cap; 0 is unlimited |
| `--connections` | env | Parallel connections per download |
| `--poll-interval <seconds>` | 15 | Seconds between polls |
| `--lookahead <n>` | 3 | How many upcoming tasks to inspect |
| `--local-map key=/path` | none | Repeatable |
| `--local-search-dir /path` | none | Repeatable |
| `--no-aria2` | off | Do not use `aria2c` |
| `--once` | off | One pass, then exit |
| `--dry-run` | off | Report what would be downloaded |
