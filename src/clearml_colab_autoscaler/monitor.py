"""Pure-APIClient observability for the Colab pool.

The monitor never calls ``Task.init()``: it reuses one long-lived ClearML task
as a scrape target and writes scalars and log records straight through
``events.add_batch``. Beyond the cost curves it derives three diagnostics -
warm GPU sitting idle with queued work (scheduling fault), warm GPU sitting
idle with no demand at all (burning compute units), and a busy worker whose
GPU utilization and power stay below thresholds. Diagnostics only alert; they
never stop a session.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from threading import Lock
from typing import Any

from .colab_cli import ColabUsage, is_tpu_tier
from .config import ScalerConfig
from .redact import redact

logger = logging.getLogger("clearml_colab_autoscaler.monitor")

# Variant bucket of the ":monitor:gpu" metric the worker agent reports.
GPU_METRIC_HASH = "5451af93e0bf68a4ab09f654b222ccae"


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _unwrap_list(response: Any, field: str) -> list[Any]:
    if response is None:
        return []
    if isinstance(response, dict):
        return list(response.get(field) or [])
    wrapped = getattr(response, field, None)
    if wrapped is not None:
        return list(wrapped)
    if isinstance(response, (str, bytes)):
        return []
    try:
        return list(response)
    except TypeError:
        return []


def _task_of(worker: Any) -> str | None:
    task = _get(worker, "task")
    if task is None:
        return None
    if isinstance(task, str):
        return task or None
    return str(_get(task, "id") or "") or None


def _queue_names_of(worker: Any) -> list[str]:
    names: list[str] = []
    single = _get(worker, "queue")
    if isinstance(single, str) and single:
        names.append(single)
    elif single is not None:
        name = _get(single, "name")
        if name:
            names.append(str(name))
    for entry in _get(worker, "queues") or []:
        name = entry if isinstance(entry, str) else _get(entry, "name")
        if name:
            names.append(str(name))
    return names


def _gpu_stats(last_metrics: Any) -> dict[str, float]:
    """Flatten the ``:monitor:gpu`` bucket into ``variant -> value``."""
    stats: dict[str, float] = {}
    if not isinstance(last_metrics, dict):
        return stats
    bucket = last_metrics.get(GPU_METRIC_HASH)
    if not isinstance(bucket, dict):
        return stats
    for entry in bucket.values():
        variant = _get(entry, "variant")
        value = _get(entry, "value")
        if variant is None or value is None:
            continue
        try:
            stats[str(variant)] = float(value)
        except (TypeError, ValueError):
            continue
    return stats


class ClearMLTaskLogHandler(logging.Handler):
    """Bounded, redacted log buffer uploaded by the monitor's owning thread."""

    _INFO_MARKERS = (
        "SPIN_UP",
        "SPIN_DOWN",
        "SESSION_GONE",
        "RECOVER_ORPHAN_TASK",
        "UPGRADE_",
        "PREEMPT",
        "ORPHAN_CLEANUP",
        "allocated ",
        "allocation failed",
        "skipping ",
    )
    _NOISY = (
        "tick summary",
        "SKIP_COOLDOWN",
        "WAIT_MIN_QUEUE",
        "WAIT_FREE_WORKER",
        "SPIN_UP_IN_FLIGHT",
    )

    def __init__(self) -> None:
        super().__init__()
        self._lock = Lock()
        self._records: deque[tuple[int, str, str]] = deque(maxlen=200)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.name.startswith("clearml_colab_autoscaler.monitor"):
                return
            message = record.getMessage()
            if any(marker in message for marker in self._NOISY):
                return
            if record.levelno < logging.WARNING:
                if record.levelno != logging.INFO or not any(
                    marker in message for marker in self._INFO_MARKERS
                ):
                    return
            if record.levelno >= logging.ERROR:
                level = "error"
            elif record.levelno >= logging.WARNING:
                level = "warning"
            else:
                level = "info"
            formatted = f"[{record.name.rsplit('.', 1)[-1]}] {redact(message)}"
            with self._lock:
                self._records.append((int(record.created * 1000), level, formatted))
        except Exception:
            self.handleError(record)

    def drain(self) -> list[tuple[int, str, str]]:
        with self._lock:
            records = list(self._records)
            self._records.clear()
            return records


class PoolMonitor:
    """Scrape balance, idle burn, and GPU health into one ClearML task."""

    def __init__(
        self,
        api_client: Any,
        config: ScalerConfig,
        state: Any,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.api_client = api_client
        self.config = config
        self.state = state
        self._clock = clock or time.time
        self._log_handler: ClearMLTaskLogHandler | None = None
        self._log_previous_level: int | None = None

    def attach_log_handler(self) -> None:
        if not (self.config.enable_monitor and self.config.monitor_forward_logs):
            return
        if self._log_handler is not None:
            return
        self._log_handler = ClearMLTaskLogHandler()
        package_logger = logging.getLogger("clearml_colab_autoscaler")
        self._log_previous_level = package_logger.level
        if package_logger.getEffectiveLevel() > logging.INFO:
            package_logger.setLevel(logging.INFO)
        package_logger.addHandler(self._log_handler)

    def detach_log_handler(self) -> None:
        if self._log_handler is None:
            return
        package_logger = logging.getLogger("clearml_colab_autoscaler")
        package_logger.removeHandler(self._log_handler)
        if self._log_previous_level is not None:
            package_logger.setLevel(self._log_previous_level)
        self._log_previous_level = None
        self._log_handler.close()
        self._log_handler = None

    def flush_logs(self) -> int:
        if self._log_handler is None:
            return 0
        records = self._log_handler.drain()
        if not records:
            return 0
        try:
            task_id = self._ensure_task()
            if task_id is None:
                return 0
            entries = [
                {
                    "task": task_id,
                    "timestamp": timestamp,
                    "type": "log",
                    "level": level,
                    "msg": message,
                }
                for timestamp, level, message in records
            ]
            return len(entries) if self._send(entries) else 0
        except Exception as exc:
            logger.warning("monitor log forwarding failed: %s", redact(str(exc)))
            return 0

    def report(
        self,
        *,
        sessions: list[Any],
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        usage: ColabUsage | None,
        account_usages: dict[str, ColabUsage] | None = None,
    ) -> dict[str, Any]:
        """Snapshot the pool, upload scalars, and store diagnostics. Never raises."""
        try:
            telemetry = self._collect(
                sessions, managed, external, queues, now, usage, account_usages
            )
        except Exception as exc:
            logger.warning("monitor snapshot failed: %s", redact(str(exc)))
            return {}
        for alert in telemetry["alerts"]:
            logger.warning("%s %s", alert["kind"], alert["detail"])
        task_id = self._ensure_task()
        if task_id is not None:
            entries = self._scalar_entries(task_id, now, telemetry)
            entries.extend(self._log_entries(task_id, now, telemetry["alerts"]))
            if entries and self._send(entries):
                self.state.monitor_step = int(self.state.monitor_step or 0) + 1
        self.state.telemetry = telemetry
        return telemetry

    # -- snapshot ---------------------------------------------------------

    def _collect(
        self,
        sessions: list[Any],
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        usage: ColabUsage | None,
        account_usages: dict[str, ColabUsage] | None = None,
    ) -> dict[str, Any]:
        hardware = {
            str(_get(session, "name")): str(_get(session, "hardware") or "").upper()
            for session in sessions
        }
        hardware_accounts = {
            str(_get(session, "name")): str(_get(session, "account") or "") for session in sessions
        }
        managed_busy = managed_idle = external_busy = external_idle = 0
        busy: list[tuple[str, str, str]] = []
        for worker in managed:
            name = self._session_of(worker)
            task_id = _task_of(worker)
            if task_id:
                managed_busy += 1
                busy.append((name, self._tier_of(worker, name, hardware), task_id))
            else:
                managed_idle += 1
        for worker in external:
            task_id = _task_of(worker)
            worker_id = str(_get(worker, "id") or "")
            if task_id:
                external_busy += 1
                busy.append((worker_id, self._tier_of(worker, "", hardware), task_id))
            else:
                external_idle += 1

        metrics = self._fetch_metrics([task_id for _, _, task_id in busy])
        rows: list[dict[str, Any]] = []
        for name, tier, task_id in busy:
            stats = metrics.get(task_id, {})
            util = stats.get("gpu_0_utilization")
            power = stats.get("gpu_0_power_draw")
            tdp = self._tdp_for(tier, name)
            tdp_pct = round(power / tdp * 100.0, 1) if power is not None and tdp else None
            rows.append(
                {
                    "name": name,
                    "task": task_id,
                    "tier": tier,
                    "gpu_utilization": util,
                    "power_draw": power,
                    "power_tdp_pct": tdp_pct,
                    "mem_usage": stats.get("gpu_0_mem_usage"),
                    "temperature": stats.get("gpu_0_temperature"),
                    "account": str(
                        hardware_accounts.get(name)
                        or (self.state.sessions.get(name) or {}).get("account")
                        or "default"
                    ),
                }
            )

        idle_burn = 0.0
        warm_idle_minutes = 0.0
        for worker in managed:
            if _task_of(worker):
                continue
            name = self._session_of(worker)
            tier = self._tier_of(worker, name, hardware)
            idle_burn += float(self.config.tier_cu_per_hour.get(tier) or 0.0)
            idle_since = (self.state.sessions.get(name) or {}).get("idle_since")
            if idle_since and self._keep_warm(name, worker):
                warm_idle_minutes = max(warm_idle_minutes, (now - float(idle_since)) / 60.0)

        # TPU runtimes carry no NVML; any GPU-shaped metric they publish is not a
        # real utilization reading and must not distort the GPU pool average.
        utils = [
            row["gpu_utilization"]
            for row in rows
            if row["gpu_utilization"] is not None and not is_tpu_tier(row["tier"])
        ]
        tdps = [row["power_tdp_pct"] for row in rows if row["power_tdp_pct"] is not None]
        total_managed = managed_busy + managed_idle
        alerts = self._warm_idle_alerts(managed, queues, hardware, now)
        alerts.extend(self._underutil_alerts(rows, now))
        usage_dict = None
        if usage is not None:
            usage_dict = {
                "balance": float(usage.balance),
                "usage_rate": float(usage.usage_rate),
                "active_assignments": int(usage.active_assignments),
            }
        return {
            "updated_at": now,
            "usage": usage_dict,
            "accounts": {
                name: {
                    "balance": float(entry.balance),
                    "usage_rate": float(entry.usage_rate),
                    "active_assignments": int(entry.active_assignments),
                }
                for name, entry in (account_usages or {}).items()
            },
            "workers": {row["name"]: row for row in rows},
            "idle_burn_cu_hr": round(idle_burn, 2),
            "pool": {
                "managed_busy": managed_busy,
                "managed_idle": managed_idle,
                "external_busy": external_busy,
                "external_idle": external_idle,
                "queue_backlog": self._backlog(queues),
                "slot_busy_pct": (
                    round(managed_busy / total_managed * 100.0, 1) if total_managed else 0.0
                ),
                "avg_gpu_util_pct": round(sum(utils) / len(utils), 1) if utils else None,
                "avg_power_tdp_pct": round(sum(tdps) / len(tdps), 1) if tdps else None,
                "warm_idle_minutes": round(warm_idle_minutes, 1),
            },
            "alerts": alerts,
        }

    def _fetch_metrics(self, task_ids: list[str]) -> dict[str, dict[str, float]]:
        """One RPC for every busy worker's last GPU telemetry."""
        by_task: dict[str, dict[str, float]] = {}
        if not task_ids:
            return by_task
        try:
            response = self.api_client.tasks.get_all(
                id=task_ids,
                only_fields=["id", "name", "last_metrics"],
            )
            for task in _unwrap_list(response, "tasks"):
                task_id = str(_get(task, "id") or "")
                if task_id:
                    by_task[task_id] = _gpu_stats(_get(task, "last_metrics"))
        except Exception as exc:
            logger.warning("hardware metrics fetch failed: %s", redact(str(exc)))
        return by_task

    def _tdp_for(self, tier: str, name: str) -> float | None:
        if is_tpu_tier(tier):
            return None  # TPU runtimes have no NVIDIA NVML TDP reference
        tdp = self.config.tier_tdp_watts.get(tier)
        if tdp:
            return float(tdp)
        if "2080ti" in name.lower():
            return 250.0
        return None

    def _keep_warm(self, session_name: str, worker: Any = None) -> bool:
        """A session stays warm when its pool's idle timeout is 0."""
        record = self.state.sessions.get(session_name) or {}
        pool_name = record.get("pool")
        if not pool_name and worker is not None:
            # A session adopted without state: its pool owns a listened queue.
            for queue in self._listened_queues(worker, session_name):
                pool = self.config.pool_for_queue(queue)
                if pool is not None:
                    pool_name = pool.name
                    break
        return self.config.is_keep_warm(str(pool_name) if pool_name else None)

    def _session_of(self, worker: Any) -> str:
        worker_id = str(_get(worker, "id") or "")
        if worker_id.startswith(self.config.workers_prefix + ":"):
            return worker_id.rsplit(":", 1)[-1]
        return worker_id

    def _tier_of(self, worker: Any, name: str, hardware: dict[str, str]) -> str:
        parts = str(_get(worker, "id") or "").split(":")
        if len(parts) >= 3 and parts[2]:
            return parts[2].upper()
        return hardware.get(name, "")

    def _backlog(self, queues: dict[str, Any]) -> int:
        total = 0
        for queue in queues.values():
            total += len(list(_get(queue, "entries") or []))
        return total

    # -- diagnostics ------------------------------------------------------

    def _warm_idle_alerts(
        self,
        managed: list[Any],
        queues: dict[str, Any],
        hardware: dict[str, str],
        now: float,
    ) -> list[dict[str, str]]:
        alerts: list[dict[str, str]] = []
        for worker in managed:
            if _task_of(worker):
                continue
            name = self._session_of(worker)
            tier = self._tier_of(worker, name, hardware)
            if not self._keep_warm(name, worker):
                continue
            idle_since = (self.state.sessions.get(name) or {}).get("idle_since")
            if not idle_since:
                continue
            minutes = (now - float(idle_since)) / 60.0
            if minutes < self.config.warm_idle_alert_minutes:
                continue
            listened = self._listened_queues(worker, name)
            backlog = self._backlog_in(queues, listened)
            if backlog > 0:
                alerts.append(
                    {
                        "kind": "WARM_GPU_IDLE_SCHEDULING_FAULT",
                        "session": name,
                        "detail": (
                            f"warm tier {tier} idle {minutes:.0f}min while {backlog} task(s) "
                            f"wait in {','.join(listened)}"
                        ),
                    }
                )
            else:
                burn = float(self.config.tier_cu_per_hour.get(tier) or 0.0)
                alerts.append(
                    {
                        "kind": "WARM_GPU_IDLE_DEMAND_DROUGHT",
                        "session": name,
                        "detail": (
                            f"warm tier {tier} idle {minutes:.0f}min with no queued work; "
                            f"burning {burn:.2f} CU/hr"
                        ),
                    }
                )
        return alerts

    def _underutil_alerts(self, rows: list[dict[str, Any]], now: float) -> list[dict[str, str]]:
        alerts: list[dict[str, str]] = []
        busy_names: set[str] = set()
        for row in rows:
            name = row["name"]
            busy_names.add(name)
            if is_tpu_tier(str(row.get("tier") or "")):
                # TPU runtimes report no NVML GPU telemetry; never alert on them.
                self._clear_underutil(name)
                continue
            util = row["gpu_utilization"]
            tdp_pct = row["power_tdp_pct"]
            low = (
                util is not None
                and float(util) < self.config.underutil_gpu_pct
                and (tdp_pct is None or float(tdp_pct) < self.config.underutil_power_pct)
            )
            if not low:
                self._clear_underutil(name)
                continue
            key = f"{name}|{row['task']}"
            since = float(self.state.underutil_since.setdefault(key, now))
            if now - since >= self.config.underutil_alert_minutes * 60.0:
                detail = f"gpu utilization {float(util):.0f}%"
                if tdp_pct is not None:
                    detail += f" and {float(tdp_pct):.1f}% TDP"
                detail += f" below thresholds for {(now - since) / 60.0:.0f} min"
                alerts.append({"kind": "GPU_UNDERUTILIZED", "session": name, "detail": detail})
        for key in list(self.state.underutil_since):
            if key.split("|", 1)[0] not in busy_names:
                self.state.underutil_since.pop(key, None)
        return alerts

    def _clear_underutil(self, name: str) -> None:
        for key in list(self.state.underutil_since):
            if key.split("|", 1)[0] == name:
                self.state.underutil_since.pop(key, None)

    def _backlog_in(self, queues: dict[str, Any], names: list[str]) -> int:
        return self._backlog({name: queues[name] for name in names if name in queues})

    def _listened_queues(self, worker: Any, name: str) -> list[str]:
        names = _queue_names_of(worker)
        if not names:
            names = [str(q) for q in (self.state.sessions.get(name) or {}).get("queues") or []]
        return names or self.config.all_queues()

    # -- ClearML monitor task --------------------------------------------

    def _ensure_task(self) -> str | None:
        if self.state.monitor_task_id:
            return str(self.state.monitor_task_id)
        try:
            project_id = self._ensure_project()
            if not project_id:
                return None
            task_id = self._find_task(project_id)
            if not task_id:
                task_id = self._create_task(project_id)
        except Exception as exc:
            logger.warning("monitor task setup failed: %s", redact(str(exc)))
            return None
        if not task_id:
            return None
        self.state.monitor_task_id = task_id
        return task_id

    def _ensure_project(self) -> str | None:
        name = self.config.monitor_project
        response = self.api_client.projects.get_all(name=name)
        for project in _unwrap_list(response, "projects"):
            if str(_get(project, "name") or "") == name:
                return str(_get(project, "id") or "") or None
        created = self.api_client.projects.create(
            name=name,
            description="Colab pool monitor created by clearml-colab-autoscaler",
        )
        return str(_get(created, "id") or "") or None

    def _find_task(self, project_id: str) -> str | None:
        response = self.api_client.tasks.get_all(
            project=[project_id],
            name=self.config.monitor_task_name,
            only_fields=["id", "name", "status"],
        )
        for task in _unwrap_list(response, "tasks"):
            if str(_get(task, "name") or "") != self.config.monitor_task_name:
                continue
            status = str(_get(task, "status") or "").lower()
            if status in {"in_progress", "created"}:
                task_id = str(_get(task, "id") or "") or None
                if task_id and status == "created":
                    self.api_client.tasks.started(task=task_id, force=True)
                return task_id
        return None

    def _create_task(self, project_id: str) -> str | None:
        created = self.api_client.tasks.create(
            name=self.config.monitor_task_name,
            type="monitor",
            project=project_id,
        )
        task_id = str(_get(created, "id") or "")
        if not task_id:
            return None
        self.api_client.tasks.started(task=task_id, force=True)
        return task_id

    def _send(self, requests: list[dict[str, Any]]) -> bool:
        try:
            self.api_client.events.add_batch(requests=requests)
            return True
        except Exception as exc:
            # The monitor task may have been deleted by hand; rebuild next round.
            self.state.monitor_task_id = None
            logger.warning("monitor upload failed; task will be recreated: %s", redact(str(exc)))
            return False

    # -- event payloads ---------------------------------------------------

    def _scalar_entries(
        self,
        task_id: str,
        now: float,
        telemetry: dict[str, Any],
    ) -> list[dict[str, Any]]:
        step = int(self.state.monitor_step or 0)
        stamp = int(now * 1000)

        def scalar(metric: str, variant: str, value: float) -> dict[str, Any]:
            return {
                "task": task_id,
                "timestamp": stamp,
                "type": "training_stats_scalar",
                "metric": metric,
                "variant": variant,
                "value": float(value),
                "iter": step,
            }

        usage = telemetry.get("usage") or {}
        pool = telemetry.get("pool") or {}
        entries: list[dict[str, Any]] = []
        if usage:
            entries.append(scalar("Colab / Balance (CU)", "balance", usage["balance"]))
            entries.append(scalar("Colab / Usage Rate (CU/hr)", "total", usage["usage_rate"]))
            if float(usage["usage_rate"]) > 0:
                hours = float(usage["balance"]) / float(usage["usage_rate"])
                entries.append(scalar("Colab / Hours Remaining", "hours", hours))
        entries.append(
            scalar("Colab / Usage Rate (CU/hr)", "idle_burn", telemetry["idle_burn_cu_hr"])
        )
        accounts = telemetry.get("accounts") or {}
        if len(accounts) > 1:
            for name, entry in accounts.items():
                entries.append(scalar("Colab / Balance (CU)", f"acct:{name}", entry["balance"]))
                entries.append(
                    scalar("Colab / Usage Rate (CU/hr)", f"acct:{name}", entry["usage_rate"])
                )
                entries.append(
                    scalar("Pool / Active Assignments", f"acct:{name}", entry["active_assignments"])
                )
        entries.append(scalar("Pool / Utilization (%)", "slot_busy_pct", pool["slot_busy_pct"]))
        for key in ("avg_gpu_util_pct", "avg_power_tdp_pct"):
            if pool.get(key) is not None:
                entries.append(scalar("Pool / Utilization (%)", key, pool[key]))
        for key in (
            "managed_busy",
            "managed_idle",
            "external_busy",
            "external_idle",
            "queue_backlog",
        ):
            entries.append(scalar("Pool / Active Workers", key, pool[key]))
        entries.append(scalar("Pool / Max Warm Idle (min)", "minutes", pool["warm_idle_minutes"]))
        for row in telemetry["workers"].values():
            if row["gpu_utilization"] is not None:
                entries.append(
                    scalar("Worker / GPU Utilization (%)", row["name"], row["gpu_utilization"])
                )
            if row["power_draw"] is not None:
                entries.append(scalar("Worker / GPU Power (W)", row["name"], row["power_draw"]))
            if row["power_tdp_pct"] is not None:
                entries.append(
                    scalar("Worker / GPU Power (% TDP)", row["name"], row["power_tdp_pct"])
                )
        return entries

    def _log_entries(
        self,
        task_id: str,
        now: float,
        alerts: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        stamp = int(now * 1000)
        return [
            {
                "task": task_id,
                "timestamp": stamp,
                "type": "log",
                "level": "warning",
                "msg": f"{alert['kind']} {alert['detail']}",
            }
            for alert in alerts
        ]
