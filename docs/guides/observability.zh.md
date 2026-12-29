# 监控与告警

分为三层，要么默认开启，要么按需启用，都不需要额外依赖：一个常驻的 ClearML 任务用于绘图，一个 HTTP 端点提供 `/healthz` 和 Prometheus `/metrics`，以及用于推送需要人工介入事件的聊天 webhook。

## ClearML 资源池监控

启用 `enable_monitor: true`（默认）后，scaler 每隔 `monitor_interval_seconds`（默认 300）查询一次 `colab usage` 和 ClearML API，并将一份快照发布到单个任务，即 `monitor_project` / `monitor_task_name`（`DevOps` / `Colab Pool Monitor`）。它从不调用 `Task.init()`：任务通过原生 API 查找或创建，标量和日志通过 `events.add_batch` 写入，上传失败时会清除缓存的 id，以便重建任务。

| 图表 | 序列 |
| --- | --- |
| `Colab / Balance (CU)` | `total`、`acct:<name>` |
| `Colab / Usage Rate (CU/hr)` | `total`（全部消耗）、`idle_burn`（无任务的托管 worker）、`acct:<name>` |
| `Colab / Hours Remaining` | `hours` |
| `Pool / Active Assignments` | `acct:<name>` |
| `Pool / Utilization (%)` | `slot_busy_pct`、各层级的利用率 |
| `Pool / Active Workers` | 按类别 |
| `Pool / Max Warm Idle (min)` | `minutes` |
| `Worker / GPU Utilization (%)` | 每个忙碌 worker 一条序列 |
| `Worker / GPU Power (W)`、`Worker / GPU Power (% TDP)` | 每个 worker 一条序列；`% TDP` 使用 `tier_tdp_watts` |

TPU 没有 NVML，因此只会出现在 CU 速率中。

### 告警

以下三种诊断会以 Python warning、监控任务上的 `log` 事件以及 `state.json` 中的 `telemetry.alerts` 三种形式上报。它们只做上报，不会停止任何会话。

| 类型 | 含义 |
| --- | --- |
| `WARM_GPU_IDLE_SCHEDULING_FAULT` | keep-warm GPU 空闲超过 `warm_idle_alert_minutes`，而其队列中仍有待处理任务 |
| `WARM_GPU_IDLE_DEMAND_DROUGHT` | 空闲且所有监听队列为空：空转耗费 `idle_burn` CU/hr |
| `GPU_UNDERUTILIZED` | 忙碌 worker 的利用率低于 `underutil_gpu_pct`，并且（存在 TDP 参考值时）功率低于 `underutil_power_pct`，持续 `underutil_alert_minutes` |

### 脱敏日志转发

启用 `monitor_forward_logs: true`（默认）后，warning、error 和关键生命周期事件会通过 `ClearMLTaskLogHandler` 转发到监控任务的控制台。每一行都先经过 `redact` 处理；每 tick 的调试信息和监控器自身的日志不在转发范围内。

## `/healthz`

```yaml
scaler:
  metrics_port: 9108
  metrics_bind: 127.0.0.1
  health_stale_seconds: 120
```

| 条件 | `/healthz` |
| --- | --- |
| 尚无 tick，且启动未满 `health_stale_seconds` | `200` |
| 上一次 tick 时 ClearML 可达，且该 tick 距今不超过 `health_stale_seconds` | `200` |
| 其他情况 | `503` |

```json
{"status": "ok", "version": "0.10.0", "last_tick_age_seconds": 4.1, "clearml_ok": true, "colab_ok": true, "accounts_total": 2, "accounts_healthy": 2}
```

Docker 镜像默认开启了这些端点：`COLAB_SCALER_METRICS_PORT=9108` 和 `COLAB_SCALER_METRICS_BIND=127.0.0.1` 是镜像默认值，所以镜像的 `HEALTHCHECK` 会每 30 秒通过回环地址调用一次 `/healthz`，不需要额外配置，容器外也访问不到。设置 `COLAB_SCALER_METRICS_PORT=0` 可同时关闭服务和健康探测。在 `--once` 或 `--dry-run` 下不会启动该服务。

## `/metrics`

同一端口上以 Prometheus 文本格式提供。所有数值都来自 tick 已经拿到的数据，不会重复抓取。

| 指标 | 类型 | 标签 |
| --- | --- | --- |
| `clearml_colab_balance_cu` | gauge | `account` |
| `clearml_colab_balance_total_cu` | gauge | |
| `clearml_colab_usage_rate_cu_hr` | gauge | `account` |
| `clearml_colab_usage_rate_total_cu_hr` | gauge | |
| `clearml_colab_idle_burn_cu_hr` | gauge | |
| `clearml_colab_active_sessions` | gauge | `account`、`tier`、`managed` |
| `clearml_colab_workers` | gauge | `kind`、`state` |
| `clearml_colab_queue_backlog` | gauge | `queue` |
| `clearml_colab_spin_up_total` | counter | `account`、`tier`、`result` |
| `clearml_colab_orphan_recoveries_total` | counter | `mode` |
| `clearml_colab_worker_gpu_utilization_pct` | gauge | `worker`、`tier` |
| `clearml_colab_worker_gpu_power_tdp_pct` | gauge | `worker`、`tier` |
| `clearml_colab_tick_duration_seconds` | gauge | |
| `clearml_colab_last_tick_timestamp_seconds` | gauge | |

### PromQL 示例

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

### Grafana 或 Prometheus 告警规则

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

!!! warning "无身份验证"
    `/healthz` 和 `/metrics` 没有身份验证。`metrics_bind` 默认为 `127.0.0.1`，因此主机或容器外部无法访问。仅当 Prometheus 位于同级容器时才设置 `metrics_bind: 0.0.0.0`（或 `COLAB_SCALER_METRICS_BIND=0.0.0.0`），并且只在 `127.0.0.1` 上发布端口，不要暴露到公网。镜像的 `HEALTHCHECK` 始终探测 `127.0.0.1`，因此绑定地址必须包含回环地址（`127.0.0.1` 或 `0.0.0.0`）。

## Webhook

```yaml
scaler:
  webhook_url: "https://hooks.example.com/services/T000/B000/XXXX"
  webhook_format: slack          # generic, slack, discord, feishu
  webhook_cooldown_seconds: 1800
  webhook_timeout_seconds: 10
```

| 格式 | 负载 |
| --- | --- |
| `generic` | JSON 形式的 `{"event", "severity", "summary", "details", "timestamp"}` |
| `slack` | `{"text": "[severity] EVENT: summary"}` |
| `discord` | `{"content": "[severity] EVENT: summary"}` |
| `feishu` | `{"msg_type": "text", "content": {"text": "..."}}` |

每种格式都是一次 `POST` 请求，使用 `Content-Type: application/json`。

### 转发哪些事件

| 事件 | 严重级别 | 去重依据 |
| --- | --- | --- |
| `WARM_GPU_IDLE_SCHEDULING_FAULT`、`WARM_GPU_IDLE_DEMAND_DROUGHT`、`GPU_UNDERUTILIZED` | warning | 会话 |
| `BALANCE_LOW`（总余额低于 `min_cu_balance`） | warning | 资源池 |
| `RECOVER_ORPHAN_TASK`（摘要标明 `clone` 或 `reset`） | warning | 任务 |
| `ORPHAN_RECOVERY_CAP_REACHED` | critical | 任务 |
| `SPIN_UP_FAILED` | warning | 队列 |

同一对象上的同一事件，每 `webhook_cooldown_seconds` 内最多发送一次。两个不同任务上的两次恢复视为两条告警。

### 密钥脱敏

webhook URL 本身就是凭据。它会在加载时注册为密钥，所以不会出现在日志行中；所有摘要、详情和错误文本都会经过 `redact`，与投递相关的日志只显示 origin（`https://hooks.example.com/REDACTED`）。webhook 失败只会产生一条 warning，不会把异常抛进 reconcile 循环。投递是同步的：端点响应慢时，一次 tick 最多可能被阻塞 `webhook_timeout_seconds`。
