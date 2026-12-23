"""Persistent scaler state: what survives a restart."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from .redact import redact

logger = logging.getLogger("clearml_colab_autoscaler.scaler")


class ScalerState:
    """Small JSON file so idle timers and creation times survive a restart."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.sessions: dict[str, dict[str, Any]] = {}
        self.booting: dict[str, dict[str, Any]] = {}
        self.migrations: dict[str, dict[str, Any]] = {}
        self.task_observations: dict[str, dict[str, Any]] = {}
        self.last_spin_attempt_at: float | None = None
        self.last_upgrade_probe_at: float | None = None
        self.consecutive_alloc_failures: int = 0
        self.lane_backoff: dict[str, dict[str, Any]] = {}
        self.monitor_task_id: str | None = None
        self.monitor_step: int = 0
        self.last_monitor_at: float | None = None
        self.last_usage: dict[str, Any] | None = None
        self.underutil_since: dict[str, float] = {}
        self.telemetry: dict[str, Any] = {}
        self.recently_stopped_workers: dict[str, dict[str, Any]] = {}
        self.recovered_orphans: dict[str, dict[str, Any]] = {}
        self.account_usage: dict[str, dict[str, Any]] = {}
        self.ghost_tasks: dict[str, float] = {}

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            backup = self.path.with_suffix(f".corrupt-{int(time.time())}")
            try:
                self.path.replace(backup)
            except OSError:
                backup = self.path
            logger.error("ignoring unreadable scaler state %s: %s", backup, redact(str(exc)))
            return
        if not isinstance(raw, dict):
            logger.error("ignoring scaler state that is not an object")
            return
        self.sessions = dict(raw.get("sessions") or {})
        self.booting = dict(raw.get("booting") or {})
        self.migrations = dict(raw.get("migrations") or {})
        self.task_observations = dict(raw.get("task_observations") or {})
        self.last_spin_attempt_at = raw.get("last_spin_attempt_at")
        self.last_upgrade_probe_at = raw.get("last_upgrade_probe_at")
        self.consecutive_alloc_failures = int(raw.get("consecutive_alloc_failures") or 0)
        # Old files have no lane_backoff. Do not copy the global freeze into lanes.
        lanes = raw.get("lane_backoff")
        self.lane_backoff = dict(lanes) if isinstance(lanes, dict) else {}
        self.monitor_task_id = raw.get("monitor_task_id") or None
        self.monitor_step = int(raw.get("monitor_step") or 0)
        self.last_monitor_at = raw.get("last_monitor_at")
        usage = raw.get("last_usage")
        self.last_usage = dict(usage) if isinstance(usage, dict) else None
        underutil = raw.get("underutil_since")
        self.underutil_since = (
            {str(key): float(value) for key, value in underutil.items()}
            if isinstance(underutil, dict)
            else {}
        )
        telemetry = raw.get("telemetry")
        self.telemetry = dict(telemetry) if isinstance(telemetry, dict) else {}
        stopped = raw.get("recently_stopped_workers")
        self.recently_stopped_workers = dict(stopped) if isinstance(stopped, dict) else {}
        recovered = raw.get("recovered_orphans")
        self.recovered_orphans = dict(recovered) if isinstance(recovered, dict) else {}
        account_usage = raw.get("account_usage")
        self.account_usage = dict(account_usage) if isinstance(account_usage, dict) else {}
        ghost_tasks = raw.get("ghost_tasks")
        self.ghost_tasks = (
            {str(key): float(value) for key, value in ghost_tasks.items()}
            if isinstance(ghost_tasks, dict)
            else {}
        )

    def save(self) -> None:
        payload = {
            "sessions": self.sessions,
            "booting": self.booting,
            "migrations": self.migrations,
            "task_observations": self.task_observations,
            "last_spin_attempt_at": self.last_spin_attempt_at,
            "last_upgrade_probe_at": self.last_upgrade_probe_at,
            "consecutive_alloc_failures": self.consecutive_alloc_failures,
            "lane_backoff": self.lane_backoff,
            "monitor_task_id": self.monitor_task_id,
            "monitor_step": self.monitor_step,
            "last_monitor_at": self.last_monitor_at,
            "last_usage": self.last_usage,
            "underutil_since": self.underutil_since,
            "telemetry": self.telemetry,
            "recently_stopped_workers": self.recently_stopped_workers,
            "recovered_orphans": self.recovered_orphans,
            "account_usage": self.account_usage,
            "ghost_tasks": self.ghost_tasks,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)
