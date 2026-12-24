# Observability

Three layers, all opt-in or on by default without extra dependencies: a long-lived ClearML task for plots, an HTTP endpoint for `/healthz` and Prometheus `/metrics`, and chat webhooks for the events that need a human.

## ClearML pool monitor

With `enable_monitor: true` (default), every `monitor_interval_seconds` (default 300) the scaler queries `colab usage` and the ClearML API and publishes one snapshot to a single task, `monitor_project` / `monitor_task_name` (`DevOps` / `Colab Pool Monitor`). It never calls `Task.init()`: the task is found or created over the raw API, scalars and log records go through `events.add_batch`, and a failed upload clears the cached id so the task is rebuilt.

| Plot | Series |
| --- | --- |
| `Colab / Balance (CU)` | `total`, `acct:<name>` |
| `Colab / Usage Rate (CU/hr)` | `total` (all burn), `idle_burn` (managed workers with no task), `acct:<name>` |
| `Colab / Hours Remaining` | `hours` |
| `Pool / Active Assignments` | `acct:<name>` |
| `Pool / Utilization (%)` | `slot_busy_pct`, per-tier utilization |
| `Pool / Active Workers` | per class |
| `Pool / Max Warm Idle (min)` | `minutes` |
| `Worker / GPU Utilization (%)` | one series per busy worker |
| `Worker / GPU Power (W)`, `Worker / GPU Power (% TDP)` | per worker; `% TDP` uses `tier_tdp_watts` |

TPUs have no NVML, so they only appear in the CU rates.

### Alerts

Three diagnostics are raised as Python warnings, `log` events on the monitor task, and `telemetry.alerts` in `state.json`. They never stop a session.

| Kind | Meaning |
| --- | --- |
| `WARM_GPU_IDLE_SCHEDULING_FAULT` | A keep-warm GPU is idle past `warm_idle_alert_minutes` while its queues hold pending work |
| `WARM_GPU_IDLE_DEMAND_DROUGHT` | Idle with every listened queue empty: it burns `idle_burn` CU/hr for nothing |
| `GPU_UNDERUTILIZED` | A busy worker below `underutil_gpu_pct` and, when a TDP reference exists, below `underutil_power_pct` for `underutil_alert_minutes` |

### Redacted log forwarding

With `monitor_forward_logs: true` (default), warnings, errors, and key lifecycle events are forwarded to the monitor task console through `ClearMLTaskLogHandler`. Every line passes through `redact` first; per-tick debug messages and the monitor's own logs are excluded.

## `/healthz`

```yaml
scaler:
  metrics_port: 9108
  metrics_bind: 127.0.0.1
  health_stale_seconds: 120
```

| Condition | `/healthz` |
| --- | --- |
| No tick yet, and less than `health_stale_seconds` since start | `200` |
| ClearML reachable on the last tick and the last tick younger than `health_stale_seconds` | `200` |
| Anything else | `503` |

```json
{"status": "ok", "version": "0.9.2", "last_tick_age_seconds": 4.1, "clearml_ok": true, "colab_ok": true, "accounts_total": 2, "accounts_healthy": 2}
```

The Docker image enables the endpoints out of the box: `COLAB_SCALER_METRICS_PORT=9108` and `COLAB_SCALER_METRICS_BIND=127.0.0.1` are image defaults, so its `HEALTHCHECK` calls `/healthz` every 30 seconds on loopback with no extra config and nothing is reachable from outside the container. Set `COLAB_SCALER_METRICS_PORT=0` to turn the server and the probe off. The server is not started under `--once` or `--dry-run`.

## `/metrics`

Prometheus text format on the same port. Every number comes from what the tick already fetched; nothing is scraped again.

| Metric | Type | Labels |
| --- | --- | --- |
| `clearml_colab_balance_cu` | gauge | `account` |
| `clearml_colab_balance_total_cu` | gauge | |
| `clearml_colab_usage_rate_cu_hr` | gauge | `account` |
| `clearml_colab_usage_rate_total_cu_hr` | gauge | |
| `clearml_colab_idle_burn_cu_hr` | gauge | |
| `clearml_colab_active_sessions` | gauge | `account`, `tier`, `managed` |
| `clearml_colab_workers` | gauge | `kind`, `state` |
| `clearml_colab_queue_backlog` | gauge | `queue` |
| `clearml_colab_spin_up_total` | counter | `account`, `tier`, `result` |
| `clearml_colab_orphan_recoveries_total` | counter | `mode` |
| `clearml_colab_worker_gpu_utilization_pct` | gauge | `worker`, `tier` |
| `clearml_colab_worker_gpu_power_tdp_pct` | gauge | `worker`, `tier` |
| `clearml_colab_tick_duration_seconds` | gauge | |
| `clearml_colab_last_tick_timestamp_seconds` | gauge | |

### Sample PromQL

```promql
# Burn across every account.
sum(rate(clearml_colab_balance_total_cu[1h]) * -1)

# Share of compute units going to idle keep-warm sessions.
clearml_colab_idle_burn_cu_hr / clearml_colab_usage_rate_total_cu_hr

# Failed allocations per lane in the last hour.
sum by (account, tier) (increase(clearml_colab_spin_up_total{result="failed"}[1h]))

# Workers running under 40% GPU utilization.
clearml_colab_worker_gpu_utilization_pct < 40
```

### Grafana or Prometheus alert rules

```yaml
groups:
  - name: colab-pool
    rules:
      - alert: ColabScalerStale
        expr: time() - clearml_colab_last_tick_timestamp_seconds > 120
        for: 5m
        labels: {severity: critical}
        annotations:
          summary: "The autoscaler has not completed a tick for 5 minutes"
      - alert: ColabBalanceLow
        expr: clearml_colab_balance_total_cu < 50
        for: 10m
        labels: {severity: warning}
        annotations:
          summary: "Total Colab balance is below 50 CU"
      - alert: ColabAccountExhausted
        expr: clearml_colab_balance_cu == 0
        for: 30m
        labels: {severity: warning}
        annotations:
          summary: "Account {{ $labels.account }} has no compute units left"
      - alert: ColabSpinUpsFailing
        expr: sum(increase(clearml_colab_spin_up_total{result="failed"}[30m])) > 3
        labels: {severity: warning}
        annotations:
          summary: "More than three failed allocations in 30 minutes"
```

!!! warning "No authentication"
    `/healthz` and `/metrics` have no authentication. `metrics_bind` defaults to `127.0.0.1`, so nothing outside the host or container can reach them. Set `metrics_bind: 0.0.0.0` (or `COLAB_SCALER_METRICS_BIND=0.0.0.0`) only for a sibling Prometheus container, publish the port on `127.0.0.1` only, and keep it off the public network. The image `HEALTHCHECK` always probes `127.0.0.1`, so a bind address must include loopback (`127.0.0.1` or `0.0.0.0`).

## Webhooks

```yaml
scaler:
  webhook_url: "https://hooks.example.com/services/T000/B000/XXXX"
  webhook_format: slack          # generic, slack, discord, feishu
  webhook_cooldown_seconds: 1800
  webhook_timeout_seconds: 10
```

| Format | Payload |
| --- | --- |
| `generic` | `{"event", "severity", "summary", "details", "timestamp"}` as JSON |
| `slack` | `{"text": "[severity] EVENT: summary"}` |
| `discord` | `{"content": "[severity] EVENT: summary"}` |
| `feishu` | `{"msg_type": "text", "content": {"text": "..."}}` |

Each is one `POST` with `Content-Type: application/json`.

### What is forwarded

| Event | Severity | Deduplicated on |
| --- | --- | --- |
| `WARM_GPU_IDLE_SCHEDULING_FAULT`, `WARM_GPU_IDLE_DEMAND_DROUGHT`, `GPU_UNDERUTILIZED` | warning | the session |
| `BALANCE_LOW` (total balance below `min_cu_balance`) | warning | the pool |
| `RECOVER_ORPHAN_TASK` (summary says `clone` or `reset`) | warning | the task |
| `ORPHAN_RECOVERY_CAP_REACHED` | critical | the task |
| `SPIN_UP_FAILED` | warning | the queue |

The same event on the same subject is sent at most once per `webhook_cooldown_seconds`. Two recoveries on two different tasks are two alerts.

### Secret redaction

The webhook URL is a credential. It is registered as a secret at load time, so it never appears in a log line; every summary, detail, and error text passes through `redact`, and log lines about delivery show only the origin (`https://hooks.example.com/REDACTED`). A failing webhook is a warning and never raises into the reconcile loop. Delivery is synchronous: a slow endpoint can hold one tick for up to `webhook_timeout_seconds`.
