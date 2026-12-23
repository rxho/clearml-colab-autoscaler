"""Multi-priority Colab pool autoscaler.

Decisions are computed from ClearML queues/workers plus ``colab sessions``.
A transient listing error never looks like an empty fleet: the tick is skipped
rather than spinning machines down or treating the account as idle.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from clearml.automation.auto_scaler import WorkerId

from .colab_cli import ColabSession, ColabTransientError, ColabUsage, is_tpu_tier
from .config import ScalerConfig
from .driver import ColabDriver
from .keepalive import KeepaliveManager
from .monitor import PoolMonitor, _unwrap_list
from .redact import redact

logger = logging.getLogger("clearml_colab_autoscaler.scaler")

PREEMPT_REASON = "Preempted by higher-priority queue"
_HIGH_COST_TIERS = frozenset({"G4", "A100", "H100"})
_STOP_RACE_WINDOW_SECONDS = 90.0
# A dying agent inside a terminating VM can poll the queue one last time. Never
# hand it a freshly re-enqueued task before this much of the race window passed.
_DYING_WORKER_DEFER_SECONDS = 60.0
_GHOST_SCAN_INTERVAL_SECONDS = 30.0


@dataclass(frozen=True)
class ScalerAction:
    kind: str
    session_name: str | None = None
    queue: str | None = None
    task_id: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class _InflightSpinUp:
    lane: str
    queue_name: str
    detail: str
    started_at: float
    thread: threading.Thread


@dataclass(frozen=True)
class _SpinUpResult:
    lane: str
    queue_name: str
    detail: str
    session_name: str | None
    metadata: dict[str, Any]
    finished_at: float
    error: str | None = None
    is_transient: bool = False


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


class ColabPoolScaler:
    """Reconcile ClearML demand with a capped pool of managed Colab sessions."""

    def __init__(
        self,
        config: ScalerConfig,
        driver: ColabDriver,
        api_client: Any,
        keepalive: KeepaliveManager | None = None,
        *,
        dry_run: bool = False,
        clock: Callable[[], float] | None = None,
        async_spin_up: bool | None = None,
    ) -> None:
        self.config = config
        self.driver = driver
        self.api_client = api_client
        self.keepalive = keepalive or driver.keepalive_manager
        self.dry_run = dry_run
        self._clock = clock or time.time
        self._async_spin_up = (
            bool(config.async_spin_up) if async_spin_up is None else async_spin_up
        )
        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, _InflightSpinUp] = {}
        self._completed_spin_ups: list[_SpinUpResult] = []
        self._last_ghost_scan = float("-inf")
        self._orphan_query_this_tick = False
        self.logger = logger
        self.state = ScalerState(config.state_path)
        self.state.load()
        self._last_account_usages: dict[str, ColabUsage] = {}
        register = getattr(self.driver, "register_session_account", None)
        if register is not None:
            # Restore session -> account routing before the first tick so stop,
            # keepalive, and bootstrap reach the owning Google account.
            for source in (self.state.sessions, self.state.booting):
                for name, record in source.items():
                    account = (record or {}).get("account")
                    if account:
                        register(name, str(account))
        self.monitor = PoolMonitor(api_client, config, self.state, clock=self._clock)
        if self.config.enable_monitor and self.config.monitor_forward_logs and not self.dry_run:
            self.monitor.attach_log_handler()
        self.last_actions: list[ScalerAction] = []
        self.driver.set_scaler(self)

    def reconcile_keepalive(self) -> list[str]:
        """Attach keepalive threads to sessions that survived a restart."""
        if self.dry_run:
            return []
        try:
            return self.keepalive.reconcile()
        except ColabTransientError as exc:
            self.logger.error(
                "startup keepalive reconcile skipped after transient colab error: %s",
                redact(str(exc)),
            )
            return []

    def shutdown(self) -> None:
        """Stop keepalive threads. Running Colab sessions are left alone."""
        self.keepalive.stop_all()
        active = self.inflight_lanes()
        if active:
            self.logger.warning(
                "shutdown with %d in-flight spin-up(s): %s; leaving Colab allocation untouched",
                len(active),
                ",".join(sorted(active)),
            )
        self.monitor.flush_logs()
        self.monitor.detach_log_handler()

    def inflight_lanes(self) -> set[str]:
        with self._inflight_lock:
            return set(self._inflight)

    def _inflight_tiers(self) -> set[str]:
        return {
            tier.strip().upper()
            for lane in self.inflight_lanes()
            for tier in lane.split(",")
            if tier.strip()
        }

    def _reap_inflight_spin_ups(self) -> list[ScalerAction]:
        with self._inflight_lock:
            completed = list(self._completed_spin_ups)
            self._completed_spin_ups.clear()
        actions: list[ScalerAction] = []
        for res in completed:
            if res.is_transient:
                self._mark_lane_transient(res.lane, res.finished_at)
                self.logger.error(
                    "spin up aborted by transient colab error: %s", res.error or ""
                )
                actions.append(
                    ScalerAction(
                        "SPIN_UP_ABORTED", queue=res.queue_name, detail=res.error or ""
                    )
                )
            elif res.error is not None:
                self._note_lane_failure(res.lane, res.finished_at)
                self.logger.error("spin up failed: %s", res.error)
                actions.append(
                    ScalerAction("SPIN_UP_FAILED", queue=res.queue_name, detail=res.error)
                )
            elif not res.session_name:
                self._note_lane_failure(res.lane, res.finished_at)
                actions.append(
                    ScalerAction(
                        "SPIN_UP_FAILED",
                        queue=res.queue_name,
                        detail=f"lane={res.lane} all tiers failed allocation",
                    )
                )
            else:
                self._note_lane_success(res.lane, res.finished_at)
                self._note_success(res.finished_at, res.session_name, metadata=res.metadata)
                actions.append(
                    ScalerAction(
                        "SPIN_UP",
                        session_name=res.session_name,
                        queue=res.queue_name,
                        detail=res.detail,
                    )
                )
        return actions

    def _run_async_spin_up(
        self, lane: str, queue_name: str, resource: dict[str, Any], detail: str
    ) -> None:
        session_name = None
        metadata: dict[str, Any] = {}
        error = None
        is_transient = False
        try:
            session_name = self.driver.spin_up_worker(
                resource=resource,
                worker_prefix=self.config.workers_prefix,
                queue_name=queue_name,
                task_id="",
            )
            if session_name and hasattr(self.driver, "session_metadata"):
                metadata = self.driver.session_metadata(session_name)
        except ColabTransientError as exc:
            is_transient = True
            error = redact(str(exc))
        except Exception as exc:
            error = redact(str(exc))
        finally:
            with self._inflight_lock:
                self._completed_spin_ups.append(
                    _SpinUpResult(
                        lane=lane,
                        queue_name=queue_name,
                        detail=detail,
                        session_name=session_name,
                        metadata=metadata,
                        finished_at=self._clock(),
                        error=error,
                        is_transient=is_transient,
                    )
                )
                handle = self._inflight.get(lane)
                if handle is not None and handle.thread is threading.current_thread():
                    self._inflight.pop(lane, None)

    def _flush_monitor_logs(self) -> None:
        if self.config.enable_monitor and self.config.monitor_forward_logs and not self.dry_run:
            self.monitor.flush_logs()

    def tick(self) -> list[ScalerAction]:
        now = self._clock()
        actions: list[ScalerAction] = []
        try:
            sessions = (
                self.driver.list_all_sessions()
                if hasattr(self.driver, "list_all_sessions")
                else self.driver.cli.list_sessions()
            )
        except ColabTransientError as exc:
            self.logger.error(
                "transient colab sessions error; skipping tick instead of assuming empty: %s",
                redact(str(exc)),
            )
            self.last_actions = actions
            self._log_tick_summary(
                sessions=None,
                managed=[],
                external=[],
                queues={},
                actions=actions,
            )
            self._flush_monitor_logs()
            return actions

        actions.extend(self._reap_inflight_spin_ups())
        if not self.dry_run and hasattr(self.driver, "reap_delayed_orphans"):
            delayed = self.driver.reap_delayed_orphans(
                sessions, now, inflight_tiers=self._inflight_tiers()
            )
            if delayed:
                cleaned_set = set(delayed)
                sessions = [
                    session for session in sessions if session.endpoint_id not in cleaned_set
                ]
                actions.append(
                    ScalerAction("ORPHAN_CLEANUP", detail=f"delayed cleaned {','.join(delayed)}")
                )
        self._remember_sessions(sessions, now)
        if not self.dry_run:
            self._attach_keepalive(sessions)
        workers = self._fetch_workers()
        online = [worker for worker in workers if self._is_online(worker, now)]
        managed, external = self._split_workers(online)
        self._clear_booting(managed)
        self._track_presence(sessions, managed, now)
        queues = self._load_queues()
        planned_down: set[str] = set()

        self._orphan_query_this_tick = False
        actions.extend(self._recover_stopped_worker_tasks(queues, now, sessions, managed))
        actions.extend(self._recover_orphans(sessions, managed, queues, now, planned_down))
        actions.extend(self._forget_missing(sessions, queues=queues))
        actions.extend(
            self._reconcile_upgrades(sessions, managed, external, queues, now, planned_down)
        )
        actions.extend(self._scale_down(sessions, managed, queues, now, planned_down))
        eligible, demand_actions = self._eligible_tasks(queues, external, now)
        actions.extend(demand_actions)
        actions.extend(
            self._scale_or_preempt(
                eligible,
                sessions,
                managed,
                external,
                queues,
                now,
                planned_down,
            )
        )
        if (
            not self.dry_run
            and self.config.ghost_worker_grace_seconds > 0
            and not self._orphan_query_this_tick
        ):
            actions.extend(
                self._recover_stopped_worker_tasks(queues, now, sessions, managed, sweep=True)
            )
        if self.config.enable_monitor and not self.dry_run and self._monitor_due(self._clock()):
            monitor_now = self._clock()
            self.state.last_monitor_at = monitor_now
            usage = self._fetch_usage(monitor_now)
            try:
                self.monitor.report(
                    sessions=sessions,
                    managed=managed,
                    external=external,
                    queues=queues,
                    now=monitor_now,
                    usage=usage,
                    account_usages=self._last_account_usages or None,
                )
            except Exception as exc:
                self.logger.warning("pool monitor failed: %s", redact(str(exc)))
        if not self.dry_run:
            self.state.save()
        self.last_actions = actions
        for action in actions:
            self.logger.info("%s %s", action.kind, action.detail)
        self._log_tick_summary(
            sessions=sessions,
            managed=managed,
            external=external,
            queues=queues,
            actions=actions,
        )
        self._flush_monitor_logs()
        return actions

    def _remember_sessions(self, sessions: list[ColabSession], now: float) -> None:
        for session in sessions:
            if not session.name.startswith(self.config.session_prefix):
                continue
            record = self.state.sessions.get(session.name)
            if record is None:
                record = {
                    "created_at": now,
                    "first_seen_at": now,
                    "idle_since": None,
                    "draining": False,
                    "ever_online": False,
                    "offline_since": None,
                    "tier": session.hardware,
                    "worker_id": "",
                }
                self.state.sessions[session.name] = record
            else:
                record.setdefault("first_seen_at", now)
                record.setdefault("created_at", record["first_seen_at"])
                record.setdefault("idle_since", None)
                record.setdefault("draining", False)
                record.setdefault("ever_online", False)
                record.setdefault("offline_since", None)
            if self._age(session.name, now) >= self.config.max_worker_age_hours * 3600:
                record["draining"] = True
            account = str(getattr(session, "account", "") or "default")
            record["account"] = account
            register = getattr(self.driver, "register_session_account", None)
            if register is not None:
                register(session.name, account)

    def _attach_keepalive(self, sessions: list[ColabSession]) -> None:
        for session in sessions:
            if session.name.startswith(self.config.session_prefix):
                if not self.keepalive.is_running(session.name):
                    self.keepalive.start(session.name)

    def _fetch_workers(self) -> list[Any]:
        workers = self.api_client.workers.get_all()
        return list(workers or [])

    def _load_queues(self) -> dict[str, Any]:
        listed = self.api_client.queues.get_all()
        by_name: dict[str, Any] = {}
        for queue in listed or []:
            name = _get(queue, "name")
            if name:
                by_name[str(name)] = queue
        resolved: dict[str, Any] = {}
        for name in self.config.queues:
            queue = by_name.get(name)
            if queue is None:
                self.logger.warning("configured queue %s was not returned by ClearML", name)
                continue
            resolved[name] = queue
        return resolved

    def _recover_orphans(
        self,
        sessions: list[ColabSession],
        managed: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        online_ids = {self._session_of(worker) for worker in managed}
        actions: list[ScalerAction] = []
        grace = self.config.boot_grace_seconds
        for session in sessions:
            if not session.name.startswith(self.config.session_prefix):
                continue
            if session.name in online_ids or session.name in planned_down:
                continue
            record = self.state.sessions.get(session.name) or {}
            if record.get("ever_online"):
                offline_since = record.get("offline_since")
                if offline_since is None or now - float(offline_since) <= grace:
                    continue
                detail = "previously online worker stayed offline past boot grace"
            elif self._age(session.name, now) <= grace:
                continue
            else:
                detail = "startup orphan has no online ClearML worker past boot grace"
            actions.extend(
                self._stop(
                    session.name,
                    "SPIN_DOWN",
                    "WOULD_SPIN_DOWN",
                    detail,
                    planned_down,
                    queues=queues,
                )
            )
        return actions

    def _forget_missing(
        self,
        sessions: list[ColabSession],
        queues: dict[str, Any] | None = None,
    ) -> list[ScalerAction]:
        listed = {session.name for session in sessions}
        actions: list[ScalerAction] = []
        registered = False
        for name in list(self.state.sessions):
            if name in listed or not name.startswith(self.config.session_prefix):
                continue
            if not self.dry_run:
                self.keepalive.stop(name)
                record = self.state.sessions.pop(name, None) or {}
                self.state.booting.pop(name, None)
                # A sudden eviction is a lost worker too: its last dequeued
                # task needs the same shutdown-race protection.
                if record.get("ever_online") or record.get("worker_id"):
                    if self._register_stopped_worker(name, record):
                        registered = True
            actions.append(
                ScalerAction(
                    "SESSION_GONE",
                    session_name=name,
                    detail="removed local state; session is already absent from colab sessions",
                )
            )
        if registered and queues is not None:
            actions.extend(self._recover_stopped_worker_tasks(queues, self._clock(), sessions))
        return actions

    def _scale_down(
        self,
        sessions: list[ColabSession],
        managed: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        actions: list[ScalerAction] = []
        by_session = {self._session_of(worker): worker for worker in managed}
        idle_candidates: list[tuple[float, str]] = []
        for session in sessions:
            name = session.name
            if not name.startswith(self.config.session_prefix) or name in planned_down:
                continue
            worker = by_session.get(name)
            if worker is None:
                continue
            record = self.state.sessions.setdefault(name, {})
            task_id = _task_id(worker)
            if task_id is not None:
                record["idle_since"] = None
                self._observe_task(name, task_id, now)
                continue
            if name in self._migration_owned_sessions():
                continue
            if record.get("draining"):
                actions.extend(
                    self._stop(
                        name,
                        "SPIN_DOWN",
                        "WOULD_SPIN_DOWN",
                        "draining worker is idle; stopping immediately",
                        planned_down,
                        queues=queues,
                    )
                )
                continue
            if self._keep_warm(name):
                continue
            if record.get("idle_since") is None:
                record["idle_since"] = now
            idle_candidates.append((float(record["idle_since"]), name, worker))

        groups: dict[tuple[str, ...], list[tuple[float, str]]] = {}
        for idle_since, name, worker in idle_candidates:
            if name in planned_down:
                continue
            listened = tuple(self._listened_queues(worker))
            groups.setdefault(listened, []).append((idle_since, name))
        for listened, members in groups.items():
            pending = self._pending_in_queues(queues, set(listened))
            excess = max(0, len(members) - pending)
            members.sort()
            released = 0
            for idle_since, name in members:
                if released >= excess:
                    break
                timeout = self._idle_timeout_seconds(name)
                if timeout <= 0 or now - idle_since < timeout:
                    continue
                actions.extend(
                    self._stop(
                        name,
                        "SPIN_DOWN",
                        "WOULD_SPIN_DOWN",
                        "idle timeout elapsed and idle workers exceed pending tasks",
                        planned_down,
                        queues=queues,
                    )
                )
                released += 1
        return actions

    def _eligible_tasks(
        self,
        queues: dict[str, Any],
        external: list[Any],
        now: float,
    ) -> tuple[list[tuple[str, str, float]], list[ScalerAction]]:
        eligible: list[tuple[str, str, float]] = []
        actions: list[ScalerAction] = []
        for queue_name in self.config.queues:
            queue = queues.get(queue_name)
            if queue is None:
                continue
            waits: list[tuple[str, float]] = []
            for entry in self._entries(queue):
                task_id = _entry_task_id(entry)
                if not task_id:
                    continue
                added = as_timestamp(_entry_added(entry))
                wait = 0.0 if added is None else max(0.0, now - added)
                waits.append((task_id, wait))
            if not waits:
                continue
            oldest = max(wait for _, wait in waits)
            idle_external = any(
                _task_id(worker) is None and _watches(worker, queue_name) for worker in external
            )
            if idle_external and oldest < self.config.free_worker_grace_seconds:
                actions.append(
                    ScalerAction(
                        "WAIT_FREE_WORKER",
                        queue=queue_name,
                        detail=(
                            f"oldest wait {oldest:.1f}s < free_worker_grace "
                            f"{self.config.free_worker_grace_seconds:.1f}s"
                        ),
                    )
                )
                continue
            logged_min_wait = False
            for task_id, wait in waits:
                if wait < self.config.min_queue_wait_seconds:
                    if not logged_min_wait:
                        actions.append(
                            ScalerAction(
                                "WAIT_MIN_QUEUE",
                                queue=queue_name,
                                task_id=task_id,
                                detail=(
                                    f"wait {wait:.1f}s < min_queue_wait "
                                    f"{self.config.min_queue_wait_seconds:.1f}s"
                                ),
                            )
                        )
                        logged_min_wait = True
                    continue
                eligible.append((queue_name, task_id, wait))
        return eligible, actions

    def _scale_or_preempt(
        self,
        eligible: list[tuple[str, str, float]],
        sessions: list[ColabSession],
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        if not eligible:
            return []
        booting = self._booting_names(sessions, managed, now, planned_down)
        idle_managed = self._idle_managed(managed, planned_down)
        occupied = self._occupied(sessions, booting, planned_down)
        active_inflight = self.inflight_lanes()
        slots = self.config.max_workers - len(occupied) - len(active_inflight)
        by_queue: dict[str, list[tuple[str, str, float]]] = {}
        for item in eligible:
            by_queue.setdefault(item[0], []).append(item)
        actions: list[ScalerAction] = []
        unmet: list[str] = []
        handled_lanes: set[str] = set()
        pool_full = slots <= 0
        spun_up = False
        for queue_name, items in by_queue.items():
            idle_cover = sum(1 for worker in idle_managed if self._listens_to(worker, queue_name))
            boot_cover = sum(1 for name in booting if self._booting_listens(name, queue_name))
            if len(items) - idle_cover - boot_cover <= 0:
                continue
            lane = self._queue_lane(queue_name)
            if lane in active_inflight:
                actions.append(
                    ScalerAction(
                        "SPIN_UP_IN_FLIGHT",
                        queue=queue_name,
                        detail=f"lane={lane} spin-up already in progress",
                    )
                )
                continue
            unmet.append(queue_name)
            if pool_full or spun_up or slots <= 0:
                continue
            if lane in handled_lanes:
                actions.append(
                    ScalerAction(
                        "SKIP_COOLDOWN",
                        queue=queue_name,
                        detail=f"lane {lane} already handled this tick",
                    )
                )
                continue
            spin_actions = self._maybe_spin_up(items, now)
            actions.extend(spin_actions)
            handled_lanes.add(lane)
            kinds = {action.kind for action in spin_actions}
            if "SPIN_UP_STARTED" in kinds:
                slots -= 1
                active_inflight.add(lane)
                if slots <= 0:
                    break
                continue
            if "SPIN_UP" in kinds:
                slots -= 1
                spun_up = True
                break
            if "WOULD_SPIN_UP" in kinds:
                slots -= 1
                if slots <= 0:
                    break
        if unmet and pool_full:
            actions.extend(self._maybe_preempt(managed, external, queues, now, planned_down))
        return actions

    def _known_account_balances(self) -> dict[str, float]:
        """Known balances for currently configured accounts (may be partial)."""
        if not getattr(self.driver, "is_multi_account", False):
            return {}
        names = set(getattr(self.driver, "account_names", lambda: [])())
        if not names:
            return {}
        return {
            name: float(entry["balance"])
            for name, entry in self.state.account_usage.items()
            if name in names and isinstance(entry, dict) and "balance" in entry
        }

    def _account_balances(self) -> dict[str, float]:
        """Per-account balances, only when every configured account reported."""
        if not getattr(self.driver, "is_multi_account", False):
            return {}
        names = set(getattr(self.driver, "account_names", lambda: [])())
        known = self._known_account_balances()
        if not names or not names <= set(known):
            return {}
        return known

    def _spin_up_resource(
        self,
        tiers: list[str],
        *,
        queues: list[str] | None = None,
        tier_queues: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """Allocation hints shared by queue spin-up and the upgrade probe."""
        return {
            "tier_fallback": list(tiers),
            "tier_queues": dict(
                self.config.tier_queues if tier_queues is None else tier_queues
            ),
            "queues": list(self.config.queues if queues is None else queues),
            "resource_name": self.config.resource_name,
            "tpu_resource_name": self.config.tpu_resource_name,
            "high_mem_tiers": list(self.config.high_mem_tiers),
            "max_account_l4": self.config.max_account_l4,
            "max_account_tpu": self.config.max_account_tpu,
            "queue_tier_fallback": dict(self.config.queue_tier_fallback),
            "account_balances": self._known_account_balances(),
            "min_cu_balance": float(self.config.min_cu_balance),
            "high_tier_min_cu_balance": float(self.config.high_tier_min_cu_balance),
            "account_selection_policy": self.config.account_selection_policy,
        }

    def _maybe_spin_up(
        self,
        eligible: list[tuple[str, str, float]],
        now: float,
    ) -> list[ScalerAction]:
        queue_name = eligible[0][0]
        lane = self._queue_lane(queue_name)
        check_at = self._clock()
        remaining = self._lane_cooldown_remaining(lane, check_at)
        if remaining > 0:
            return [
                ScalerAction(
                    "SKIP_COOLDOWN",
                    queue=queue_name,
                    detail=f"lane={lane} spin-up cooldown {remaining:.1f}s remaining",
                )
            ]
        detail = (
            f"queues={','.join(self.config.queues)} "
            f"demand={len(eligible)} first_queue={queue_name}"
        )
        if self.dry_run:
            return [ScalerAction("WOULD_SPIN_UP", queue=queue_name, detail=detail)]
        tiers = self.config.queue_tier_fallback.get(queue_name, self.config.tier_fallback)
        tiers, guard = self._apply_balance_guard(queue_name, list(tiers))
        if guard is not None:
            return [guard]
        self._mark_lane_attempt(lane, check_at)
        resource = self._spin_up_resource(tiers)
        if self._async_spin_up:
            thread = threading.Thread(
                target=self._run_async_spin_up,
                args=(lane, queue_name, resource, detail),
                name=f"spin-up-{lane}",
                daemon=True,
            )
            handle = _InflightSpinUp(lane, queue_name, detail, check_at, thread)
            with self._inflight_lock:
                self._inflight[lane] = handle
            thread.start()
            return [
                ScalerAction(
                    "SPIN_UP_STARTED", queue=queue_name, detail=f"lane={lane} {detail}"
                )
            ]
        try:
            session_name = self.driver.spin_up_worker(
                resource=resource,
                worker_prefix=self.config.workers_prefix,
                queue_name=queue_name,
                task_id="",
            )
        except ColabTransientError as exc:
            self._mark_lane_transient(lane, self._clock())
            self.logger.error("spin up aborted by transient colab error: %s", redact(str(exc)))
            return [
                ScalerAction(
                    "SPIN_UP_ABORTED",
                    queue=queue_name,
                    detail=redact(str(exc)),
                )
            ]
        except Exception as exc:
            self._note_lane_failure(lane, self._clock())
            self.logger.error("spin up failed: %s", redact(str(exc)))
            return [ScalerAction("SPIN_UP_FAILED", queue=queue_name, detail=redact(str(exc)))]
        if not session_name:
            self._note_lane_failure(lane, self._clock())
            return [
                ScalerAction(
                    "SPIN_UP_FAILED",
                    queue=queue_name,
                    detail=f"lane={lane} all tiers failed allocation",
                )
            ]
        finished_at = self._clock()
        self._note_lane_success(lane, finished_at)
        self._note_success(finished_at, session_name)
        return [ScalerAction("SPIN_UP", session_name=session_name, queue=queue_name, detail=detail)]

    def _maybe_preempt(
        self,
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        if not self.config.enable_preemption:
            return []
        ready_queue = None
        for queue_name in self.config.high_priority_queues:
            oldest = self._oldest_wait(queues.get(queue_name), now)
            if oldest is not None and oldest >= self.config.preemption_wait_seconds:
                ready_queue = queue_name
                break
        if ready_queue is None:
            return []
        # Only the queue that is actually blocked matters. An idle worker on
        # another high-priority queue must not suppress preemption here.
        if self._idle_for_queue(managed, external, ready_queue, planned_down):
            return []
        for worker in managed:
            task_id = _task_id(worker)
            if task_id is None:
                continue
            # Cross-accelerator isolation: a blocked GPU queue never preempts a
            # TPU worker, and a blocked TPU queue never preempts a GPU worker.
            if not self._listens_to(worker, ready_queue):
                continue
            queue_name = self._running_queue_name(worker, queues)
            if queue_name not in self.config.preemptible_queues:
                continue
            tags = self._task_tags(task_id)
            if self.config.preemptible_tag not in tags:
                continue
            detail = (
                f"task={task_id} queue={queue_name} tag={self.config.preemptible_tag} "
                f"blocked_by={ready_queue}"
            )
            if self.dry_run:
                return [
                    ScalerAction(
                        "WOULD_PREEMPT",
                        queue=queue_name,
                        task_id=task_id,
                        detail=detail,
                    )
                ]
            try:
                self._preempt_task(task_id, queue_name)
            except Exception as exc:
                self.logger.error("preemption of %s failed: %s", task_id, redact(str(exc)))
                return [
                    ScalerAction(
                        "PREEMPT_FAILED",
                        queue=queue_name,
                        task_id=task_id,
                        detail=redact(str(exc)),
                    )
                ]
            return [ScalerAction("PREEMPT", queue=queue_name, task_id=task_id, detail=detail)]
        return []

    def _preempt_task(self, task_id: str, queue_name: str) -> None:
        self.api_client.tasks.stop(task=task_id, status_reason=PREEMPT_REASON)
        self.api_client.tasks.reset(
            task=task_id,
            clear_all=False,
            delete_external_artifacts=False,
            delete_output_models=False,
        )
        self.api_client.tasks.enqueue(task=task_id, queue_name=queue_name)

    def _stop(
        self,
        session_name: str,
        live_kind: str,
        dry_kind: str,
        detail: str,
        planned_down: set[str],
        queues: dict[str, Any] | None = None,
    ) -> list[ScalerAction]:
        if self.dry_run:
            planned_down.add(session_name)
            return [ScalerAction(dry_kind, session_name=session_name, detail=detail)]
        try:
            self.driver.spin_down_worker(session_name)
        except Exception as exc:
            self.logger.error("spin down %s failed: %s", session_name, redact(str(exc)))
            return [
                ScalerAction(
                    "SPIN_DOWN_FAILED",
                    session_name=session_name,
                    detail=redact(str(exc)),
                )
            ]
        if not getattr(self.driver, "last_stop_verified", False):
            return [
                ScalerAction(
                    "SPIN_DOWN_UNVERIFIED",
                    session_name=session_name,
                    detail=detail + "; stop not confirmed, keeping local state",
                )
            ]
        planned_down.add(session_name)
        record = self.state.sessions.pop(session_name, None) or {}
        self.state.booting.pop(session_name, None)
        actions = [ScalerAction(live_kind, session_name=session_name, detail=detail)]
        if self._register_stopped_worker(session_name, record):
            # A worker pulled a task from the queue while we were stopping it.
            if queues is not None:
                actions.extend(self._recover_stopped_worker_tasks(queues, self._clock()))
        return actions

    def _register_stopped_worker(self, session_name: str, record: dict[str, Any]) -> str:
        """Remember the dead worker's id so its last dequeue can be recovered."""
        worker_id = str(record.get("worker_id") or "") or self._fallback_worker_id(
            session_name, record
        )
        if not worker_id:
            return ""
        self.state.recently_stopped_workers[worker_id] = {
            "session_name": session_name,
            "stopped_at": self._clock(),
            "queues": list(record.get("queues") or self.config.queues),
        }
        return worker_id

    def _fallback_worker_id(self, session_name: str, record: dict[str, Any]) -> str:
        tier = str(record.get("tier") or "").upper() or self._session_tier(session_name)
        if not tier:
            return ""
        try:
            return self.driver.build_worker_id(
                self.config.workers_prefix,
                tier,
                session_name,
            )
        except Exception:
            return ""

    def _recover_stopped_worker_tasks(
        self,
        queues: dict[str, Any],
        now: float,
        sessions: list[ColabSession] | None = None,
        managed: list[Any] | None = None,
        *,
        sweep: bool = False,
    ) -> list[ScalerAction]:
        """Requeue tasks stranded by a lost worker.

        ``sweep`` enables the ghost-worker scan. Callers run it at the end of a
        tick only; a recovery query already made after stopping a worker in the
        same tick covers the race, and its result is never reused across a stop.

        Two paths share one recovery routine: tasks dequeued by a worker that
        was just stopped (the shutdown race), and tasks bound to a managed
        worker whose Colab session is gone while ClearML no longer lists it
        (a ghost left by a restart or an eviction outside the race window).
        """
        stopped = self.state.recently_stopped_workers
        for worker_id in list(stopped):
            entry = stopped[worker_id]
            if now - float(entry.get("stopped_at") or now) > _STOP_RACE_WINDOW_SECONDS:
                stopped.pop(worker_id, None)
        for task_id in list(self.state.recovered_orphans):
            entry = self.state.recovered_orphans[task_id]
            recovered_at = float(entry.get("recovered_at") or 0.0)
            if now - recovered_at > 24 * 3600:
                self.state.recovered_orphans.pop(task_id, None)
        live_sessions = {session.name for session in (sessions or ())}
        online_managed = {str(_get(worker, "id") or "") for worker in (managed or [])}
        eligible_stopped = {
            worker_id: entry
            for worker_id, entry in stopped.items()
            if str(entry.get("session_name") or "") not in live_sessions
        }
        ghost_grace = float(self.config.ghost_worker_grace_seconds)
        can_sweep_ghosts = sweep and sessions is not None and managed is not None
        if can_sweep_ghosts:
            can_sweep_ghosts = ghost_grace > 0
        if not eligible_stopped and not can_sweep_ghosts:
            # Grace clocks belong to the sweep; a race-window call keeps them.
            return []
        if not eligible_stopped and now - self._last_ghost_scan < _GHOST_SCAN_INTERVAL_SECONDS:
            # Nothing is racing; the ghost sweep does not need every tick.
            return []
        if not eligible_stopped:
            self._last_ghost_scan = now
        try:
            response = self.api_client.tasks.get_all(
                status=["in_progress"],
                only_fields=[
                    "id",
                    "name",
                    "status",
                    "last_worker",
                    "last_iteration",
                    "execution",
                    "script",
                    "started",
                ],
            )
        except Exception as exc:
            self.logger.warning("orphan recovery query failed: %s", redact(str(exc)))
            return []
        self._orphan_query_this_tick = True
        migrated = set(self.state.migrations)
        for record in self.state.migrations.values():
            migrated.add(str(record.get("old_task_id") or ""))
            migrated.add(str(record.get("new_task_id") or ""))
        actions: list[ScalerAction] = []
        ghosts: dict[str, float] = {}
        prefix = f"{self.config.workers_prefix}:"
        for task in _unwrap_list(response, "tasks"):
            task_id = str(_get(task, "id") or "")
            last_worker = str(_get(task, "last_worker") or "")
            if not task_id or task_id in migrated or task_id in self.state.recovered_orphans:
                continue
            record = eligible_stopped.get(last_worker)
            if record is not None:
                # The Colab session is gone but ClearML may still list the
                # agent for a few seconds while the VM dies. Re-enqueue now and
                # that agent can dequeue the fresh task before it exits.
                if last_worker in online_managed and (
                    now - float(record.get("stopped_at") or now) < _DYING_WORKER_DEFER_SECONDS
                ):
                    detail = (
                        f"task {task_id} on worker {last_worker}; recovery deferred, "
                        "worker still online in ClearML"
                    )
                    self.logger.info("%s", detail)
                    actions.append(
                        ScalerAction(
                            "ORPHAN_RECOVERY_DEFERRED",
                            session_name=str(record.get("session_name") or ""),
                            task_id=task_id,
                            detail=detail,
                        )
                    )
                    continue
                record = dict(record)
            elif (
                sessions is not None
                and can_sweep_ghosts
                and last_worker.startswith(prefix)
                and last_worker.rsplit(":", 1)[-1] not in live_sessions
                and last_worker not in online_managed
            ):
                first_seen = self.state.ghost_tasks.setdefault(task_id, now)
                if now - first_seen < ghost_grace:
                    ghosts[task_id] = first_seen
                    continue
                session_name = last_worker.rsplit(":", 1)[-1]
                record = dict(self.state.sessions.get(session_name) or {})
                record.setdefault("session_name", session_name)
                record.setdefault("queues", list(self.config.queues))
                ghosts[task_id] = first_seen
            else:
                continue
            action = self._recover_orphan_task(task, task_id, last_worker, record, queues, now)
            if action is not None:
                actions.append(action)
                ghosts.pop(task_id, None)
        if can_sweep_ghosts:
            self.state.ghost_tasks = ghosts
        return actions

    def _lineage_attempt(self, task_id: str) -> tuple[int, str]:
        """(attempt number of this task, root task of its lineage).

        A clone inherits its lineage from the parent record that names it as
        ``new_task_id``; an unknown task starts a lineage of its own.
        """
        recovered = self.state.recovered_orphans
        entry = recovered.get(task_id)
        if entry is None:
            entry = next(
                (
                    candidate
                    for candidate in recovered.values()
                    if candidate.get("new_task_id") == task_id
                ),
                None,
            )
        if entry is None:
            return 1, task_id
        return int(entry.get("attempt") or 1), str(entry.get("root_task_id") or task_id)

    def _recover_orphan_task(
        self,
        task: Any,
        task_id: str,
        last_worker: str,
        record: dict[str, Any],
        queues: dict[str, Any],
        now: float,
    ) -> ScalerAction | None:
        """Stop, clone or reset, and re-enqueue one stranded task."""
        try:
            attempt, root_task_id = self._lineage_attempt(task_id)
            if attempt >= int(self.config.max_orphan_recoveries):
                self.logger.warning(
                    "ORPHAN_RECOVERY_CAP_REACHED task %s (lineage root %s) hit "
                    "max_orphan_recoveries %s; leaving it in_progress on %s",
                    task_id,
                    root_task_id,
                    self.config.max_orphan_recoveries,
                    last_worker,
                )
                # Recorded so the cap is evaluated once, not on every tick.
                self.state.recovered_orphans[task_id] = {
                    "new_task_id": "",
                    "recovered_at": now,
                    "root_task_id": root_task_id,
                    "attempt": attempt,
                    "capped": True,
                }
                return ScalerAction(
                    "ORPHAN_RECOVERY_CAP_REACHED",
                    session_name=str(record.get("session_name") or ""),
                    task_id=task_id,
                    detail=(
                        f"task {task_id} reached max_orphan_recoveries "
                        f"{self.config.max_orphan_recoveries}; not recovered again"
                    ),
                )
            target_queue = self._orphan_target_queue(task, record, queues)
            org_pip = _org_pip_requirements(task)
            artifact_names = _artifact_keys(_get(_get(task, "execution"), "artifacts"))
            raw_iter = _get(task, "last_iteration")
            last_iter = (
                int(raw_iter)
                if isinstance(raw_iter, (int, float)) and not isinstance(raw_iter, bool)
                else 0
            )
            mode = self.config.orphan_recovery_mode
            if mode == "always_clone":
                use_clone = True
            elif mode == "reset":
                use_clone = False
            else:  # clone_if_progress
                use_clone = bool(artifact_names) or last_iter > 0
            lineage = {
                "root_task_id": root_task_id,
                "attempt": attempt + 1,
            }
            if use_clone:
                # Mid-run eviction: an in-place reset would wipe the task's
                # artifacts and iteration counter. Clone instead; the parent
                # task and its Fileserver checkpoints stay untouched.
                self.api_client.tasks.stop(
                    task=task_id,
                    force=True,
                    status_reason="Recovered from worker loss; cloned to preserve artifacts",
                )
                cloned = self.api_client.tasks.clone(task=task_id, new_task_parent=task_id)
                new_task_id = _clone_task_id(cloned)
                if org_pip:
                    self._restore_org_pip(new_task_id, task)
                self.api_client.tasks.enqueue(task=new_task_id, queue_name=target_queue)
                self.state.recovered_orphans[task_id] = {
                    "new_task_id": new_task_id,
                    "recovered_at": now,
                    **lineage,
                }
                detail = (
                    f"task {task_id} had {len(artifact_names)} artifact(s) and iteration "
                    f"{last_iter} on lost worker {last_worker}; stopped parent and "
                    f"cloned to {new_task_id} in {target_queue}"
                )
                action_task_id = new_task_id
            else:
                self.api_client.tasks.stop(
                    task=task_id,
                    force=True,
                    status_reason="Recovered from worker shutdown race",
                )
                self.api_client.tasks.reset(task=task_id, force=True, clear_all=False)
                if org_pip:
                    self._restore_org_pip(task_id, task)
                self.api_client.tasks.enqueue(task=task_id, queue_name=target_queue)
                # Reset in place reuses the task id: keep the record so the
                # task is neither recovered twice nor recovered beyond the cap.
                self.state.recovered_orphans[task_id] = {
                    "new_task_id": task_id,
                    "recovered_at": now,
                    **lineage,
                }
                detail = (
                    f"task {task_id} was dequeued by stopped worker {last_worker}; "
                    f"requeued to {target_queue}"
                )
                action_task_id = task_id
        except Exception as exc:
            self.logger.warning(
                "orphan recovery of %s failed: %s",
                task_id,
                redact(str(exc)),
            )
            return None
        self.logger.warning("%s", detail)
        return ScalerAction(
            "RECOVER_ORPHAN_TASK",
            session_name=str(record.get("session_name") or ""),
            task_id=action_task_id,
            queue=target_queue,
            detail=detail,
        )

    def _orphan_target_queue(
        self,
        task: Any,
        record: dict[str, Any],
        queues: dict[str, Any],
    ) -> str:
        raw = _get(_get(task, "execution"), "queue")
        if raw:
            name = str(raw)
            if name in queues:
                return name
            by_id = {
                str(_get(queue, "id") or ""): queue_name for queue_name, queue in queues.items()
            }
            mapped = by_id.get(name)
            if mapped:
                return mapped
        for queue_name in record.get("queues") or ():
            if queue_name != self.config.upgrade_queue:
                return str(queue_name)
        for queue_name in self.config.queues:
            if queue_name != self.config.upgrade_queue:
                return queue_name
        return self.config.queues[0]

    def _note_success(
        self, now: float, session_name: str, metadata: dict[str, Any] | None = None
    ) -> None:
        if not metadata:
            if hasattr(self.driver, "session_metadata"):
                metadata = self.driver.session_metadata(session_name)
            else:
                metadata = self.driver.last_metadata or {}
        metadata = metadata or {}
        queues = list(metadata.get("queues") or self.config.queues)
        self.state.booting[session_name] = {
            "started_at": now,
            "queues": queues,
            "tier": metadata.get("tier", ""),
        }
        record = self.state.sessions.setdefault(
            session_name,
            {
                "created_at": now,
                "first_seen_at": now,
                "idle_since": None,
                "draining": False,
                "ever_online": False,
                "offline_since": None,
            },
        )
        record["created_at"] = now
        record["first_seen_at"] = record.get("first_seen_at") or now
        record["tier"] = metadata.get("tier", record.get("tier", ""))
        record["queues"] = list(metadata.get("queues") or record.get("queues") or [])
        record["worker_id"] = metadata.get("worker_id", "")
        record["draining"] = False
        account = str(metadata.get("account") or "default")
        record["account"] = account
        self.state.booting[session_name]["account"] = account

    def _queue_lane(self, queue_name: str) -> str:
        tiers = self.config.queue_tier_fallback.get(queue_name) or self.config.tier_fallback
        return ",".join(str(tier) for tier in tiers)

    def _lane_record(self, lane: str) -> dict[str, Any]:
        record = self.state.lane_backoff.get(lane)
        if not isinstance(record, dict):
            record = {}
            self.state.lane_backoff[lane] = record
        record.setdefault("last_spin_attempt_at", None)
        record.setdefault("consecutive_alloc_failures", 0)
        record.setdefault("last_attempt_transient", False)
        return record

    def _mark_lane_attempt(self, lane: str, now: float) -> None:
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        record["last_attempt_transient"] = False

    def _mark_lane_transient(self, lane: str, now: float) -> None:
        """Base cooldown only. A TLS blip must not double the lane's failure count."""
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        record["last_attempt_transient"] = True

    def _note_lane_failure(self, lane: str, now: float) -> None:
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        failures = int(record.get("consecutive_alloc_failures") or 0) + 1
        record["consecutive_alloc_failures"] = failures
        record["last_attempt_transient"] = False

    def _note_lane_success(self, lane: str, now: float) -> None:
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        record["consecutive_alloc_failures"] = 0
        record["last_attempt_transient"] = False

    def _apply_balance_guard(
        self,
        queue_name: str,
        tiers: list[str],
    ) -> tuple[list[str], ScalerAction | None]:
        """Low CU balance: block all spin-ups, or only the high-cost tiers."""
        usage = self.state.last_usage
        if not usage:
            return tiers, None
        balance = float(usage.get("balance") or 0.0)
        floor = float(self.config.min_cu_balance)
        multi = getattr(self.driver, "is_multi_account", False)
        balances = self._account_balances()
        known = self._known_account_balances()
        # With several accounts the pool is only starved once every account has
        # reported and NO account can pay; partial readings defer to the driver,
        # while legacy aggregate-only state still uses last_usage.
        blocked = False
        if floor > 0:
            if balances:
                blocked = not any(value >= floor for value in balances.values())
            elif not (multi and known):
                blocked = balance < floor
        if blocked:
            return [], ScalerAction(
                "SKIP_LOW_BALANCE",
                queue=queue_name,
                detail=f"balance {balance:.2f} CU is below min_cu_balance {floor:.2f}",
            )
        high_floor = float(self.config.high_tier_min_cu_balance)
        strip_high = False
        if high_floor > 0:
            if balances:
                strip_high = not any(value >= high_floor for value in balances.values())
            elif not (multi and known):
                strip_high = balance < high_floor
        if strip_high:
            kept = [tier for tier in tiers if str(tier).upper() not in _HIGH_COST_TIERS]
            dropped = [tier for tier in tiers if str(tier).upper() in _HIGH_COST_TIERS]
            if not kept:
                return [], ScalerAction(
                    "SKIP_LOW_BALANCE",
                    queue=queue_name,
                    detail=(
                        f"balance {balance:.2f} CU is below high_tier_min_cu_balance "
                        f"{high_floor:.2f} and no low-cost tier remains"
                    ),
                )
            if dropped:
                self.logger.info(
                    "balance %.2f CU below high-tier floor %.2f; skipping tiers %s",
                    balance,
                    high_floor,
                    ",".join(dropped),
                )
            return kept, None
        return tiers, None

    def _monitor_due(self, now: float) -> bool:
        last = self.state.last_monitor_at
        if last is None:
            return True
        return now - float(last) >= self.config.monitor_interval_seconds

    def _fetch_usage(self, now: float) -> ColabUsage | None:
        self._last_account_usages = {}
        if getattr(self.driver, "is_multi_account", False) and hasattr(
            self.driver, "get_all_usage"
        ):
            per_account = self.driver.get_all_usage()
            self._last_account_usages = dict(per_account)
            for name, entry in per_account.items():
                self.state.account_usage[name] = {
                    "balance": float(entry.balance),
                    "usage_rate": float(entry.usage_rate),
                    "active_assignments": int(entry.active_assignments),
                    "fetched_at": now,
                }
            if not per_account:
                return None
            usage = ColabUsage(
                balance=sum(float(entry.balance) for entry in per_account.values()),
                usage_rate=sum(float(entry.usage_rate) for entry in per_account.values()),
                active_assignments=sum(
                    int(entry.active_assignments) for entry in per_account.values()
                ),
            )
        else:
            try:
                usage = self.driver.cli.get_usage()
            except Exception as exc:
                self.logger.warning("colab usage fetch failed: %s", redact(str(exc)))
                return None
        self.state.last_usage = {
            "balance": float(usage.balance),
            "usage_rate": float(usage.usage_rate),
            "active_assignments": int(usage.active_assignments),
            "fetched_at": now,
        }
        return usage

    def _lane_cooldown_remaining(self, lane: str, now: float) -> float:
        record = self.state.lane_backoff.get(lane) or {}
        last = record.get("last_spin_attempt_at")
        if last is None:
            return 0.0
        delay = float(self.config.spin_up_cooldown_seconds)
        if not record.get("last_attempt_transient"):
            failures = int(record.get("consecutive_alloc_failures") or 0)
            if failures:
                cap = float(self.config.max_alloc_backoff_seconds)
                delay = min(delay * (2 ** (failures - 1)), cap)
        return max(0.0, delay - (now - float(last)))

    def _booting_names(
        self,
        sessions: list[ColabSession],
        managed: list[Any],
        now: float,
        planned_down: set[str],
    ) -> set[str]:
        online_ids = {self._session_of(worker) for worker in managed}
        names: set[str] = set()
        for name, info in self.state.booting.items():
            if name in planned_down:
                continue
            started = float(info.get("started_at", now))
            if now - started <= self.config.boot_grace_seconds:
                names.add(name)
        for session in sessions:
            name = session.name
            if not name.startswith(self.config.session_prefix) or name in planned_down:
                continue
            if name in online_ids:
                continue
            if self._age(name, now) <= self.config.boot_grace_seconds:
                names.add(name)
        return names

    def _occupied(
        self,
        sessions: list[ColabSession],
        booting: set[str],
        planned_down: set[str],
    ) -> set[str]:
        listed = {
            session.name
            for session in sessions
            if session.name.startswith(self.config.session_prefix)
            and session.name not in planned_down
        }
        pending_boot = {name for name in booting if name not in planned_down}
        return listed | pending_boot

    def _idle_managed(self, managed: list[Any], planned_down: set[str]) -> list[Any]:
        idle = []
        for worker in managed:
            session_name = self._session_of(worker)
            if not session_name or session_name in planned_down:
                continue
            if _task_id(worker) is not None:
                continue
            record = self.state.sessions.get(session_name) or {}
            if record.get("draining"):
                continue
            idle.append(worker)
        return idle

    def _idle_for_queue(
        self,
        managed: list[Any],
        external: list[Any],
        queue_name: str,
        planned_down: set[str],
    ) -> bool:
        # Managed Colab workers are launched with every configured queue, so an
        # idle one can claim a high-priority task without preemption.
        idle = self._idle_managed(managed, planned_down)
        if any(self._listens_to(worker, queue_name) for worker in idle):
            return True
        return any(
            _task_id(worker) is None and _watches(worker, queue_name) for worker in external
        )

    def _track_presence(self, sessions: list[ColabSession], managed: list[Any], now: float) -> None:
        online_ids = {self._session_of(worker) for worker in managed}
        for session in sessions:
            if not session.name.startswith(self.config.session_prefix):
                continue
            record = self.state.sessions.get(session.name)
            if record is None:
                continue
            record.setdefault("ever_online", False)
            record.setdefault("offline_since", None)
            if session.name in online_ids:
                record["ever_online"] = True
                record["offline_since"] = None
            elif record.get("ever_online") and record.get("offline_since") is None:
                record["offline_since"] = now

    def _running_queue_name(self, worker: Any, queues: dict[str, Any]) -> str:
        queue = _get(worker, "queue")
        name = _queue_name(queue)
        known = set(self.config.queues) | set(self.config.preemptible_queues)
        if name in known:
            return name
        queue_id = name if isinstance(queue, str) else str(_get(queue, "id") or "")
        if not queue_id:
            return name
        for queue_name, queue_obj in queues.items():
            if str(_get(queue_obj, "id") or "") == queue_id:
                return queue_name
        return name

    def _log_tick_summary(
        self,
        *,
        sessions: list[ColabSession] | None,
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        actions: list[ScalerAction],
    ) -> None:
        if sessions is None:
            self.logger.info(
                "tick summary dry_run=%s sessions=unknown managed=unknown active_l4=unknown "
                "active_tpu=unknown inflight=%s online_managed=%s online_external=%s "
                "pending=unknown "
                "actions=%s",
                self.dry_run,
                len(self.inflight_lanes()),
                len(managed),
                len(external),
                len(actions),
            )
            return
        prefix = self.config.session_prefix
        managed_sessions = [session for session in sessions if session.name.startswith(prefix)]
        active_l4 = sum(1 for session in sessions if session.hardware.strip().upper() == "L4")
        active_tpu = sum(1 for session in sessions if session.is_tpu)
        self.logger.info(
            "tick summary dry_run=%s sessions=%s managed=%s active_l4=%s active_tpu=%s "
            "inflight=%s online_managed=%s online_external=%s pending=%s actions=%s",
            self.dry_run,
            len(sessions),
            len(managed_sessions),
            active_l4,
            active_tpu,
            len(self.inflight_lanes()),
            len(managed),
            len(external),
            self._pending_count(queues),
            len(actions),
        )

    def _reconcile_upgrades(
        self,
        sessions: list[ColabSession],
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        if not self.config.enable_gpu_upgrade:
            return []
        actions: list[ScalerAction] = []
        for key in list(self.state.migrations):
            actions.extend(
                self._advance_migration(
                    key, sessions, managed, external, queues, now, planned_down
                )
            )
        if self.state.migrations:
            return actions
        candidate = self._upgrade_candidate(managed, now)
        if candidate is None:
            return actions
        session_name, task_id = candidate
        if self.dry_run:
            return [
                ScalerAction(
                    "WOULD_UPGRADE",
                    session_name=session_name,
                    task_id=task_id,
                    detail=f"would move {task_id} via {self.config.upgrade_queue}",
                )
            ]
        reused = self._reusable_upgrade_target(managed, external)
        if reused:
            self._start_source_stop(session_name, task_id, reused, now, acquired=False)
            actions.append(
                ScalerAction(
                    "UPGRADE_REUSE",
                    session_name=session_name,
                    task_id=task_id,
                    detail=f"reusing idle target {reused}",
                )
            )
            return actions
        probe_allowed = self._upgrade_probe_allowed(now)
        capacity_allows = self._upgrade_capacity_allows_probe(sessions, now)
        if not probe_allowed or not capacity_allows:
            return actions
        target = self._probe_upgrade_target(now)
        self.state.last_upgrade_probe_at = self._clock()
        if not target:
            return [
                ScalerAction(
                    "UPGRADE_PROBE_SKIPPED",
                    session_name=session_name,
                    task_id=task_id,
                    detail="target tier unavailable; source left running",
                )
            ]
        self.state.migrations[session_name] = {
            "state": "WAITING_TARGET_ONLINE",
            "source_session": session_name,
            "old_task_id": task_id,
            "target_session": target,
            "new_task_id": None,
            "started_at": now,
            "stop_requested_at": None,
        }
        return [
            ScalerAction(
                "UPGRADE_ACQUIRED",
                session_name=target,
                task_id=task_id,
                detail=f"acquired upgrade target for {session_name}",
            )
        ]

    def _upgrade_candidate(self, managed: list[Any], now: float) -> tuple[str, str] | None:
        for worker in managed:
            session_name = self._session_of(worker)
            if not session_name or session_name in self.state.migrations:
                continue
            if is_tpu_tier(self._session_tier(session_name)):
                continue  # GPU upgrade paths never touch TPU sessions
            if self._session_tier(session_name) not in self.config.upgrade_from_tiers:
                continue
            task_id = _task_id(worker)
            if not task_id:
                continue
            self._observe_task(session_name, task_id, now)
            if self.config.upgrade_tag not in self._task_tags(task_id):
                continue
            if self._task_status(task_id) in {"completed", "stopped", "failed", "aborted"}:
                continue
            runtime = self._task_runtime(session_name, _get(worker, "task"), now)
            if runtime < self.config.upgrade_min_runtime_seconds:
                continue
            return session_name, task_id
        return None

    def _reusable_upgrade_target(self, managed: list[Any], external: list[Any]) -> str | None:
        for worker in managed:
            if _task_id(worker) is not None:
                continue
            session_name = self._session_of(worker)
            if is_tpu_tier(self._session_tier(session_name)):
                continue
            if self._session_tier(session_name) in self.config.upgrade_from_tiers:
                continue
            if (self.state.sessions.get(session_name) or {}).get("draining"):
                continue
            if self._listens_to(worker, self.config.upgrade_queue):
                return session_name
        for worker in external:
            if _task_id(worker) is None and _watches(worker, self.config.upgrade_queue):
                return str(_get(worker, "id") or "")
        return None

    def _upgrade_probe_allowed(self, now: float) -> bool:
        upgrade_lane = ",".join(str(tier) for tier in self.config.upgrade_to_tiers)
        if self._lane_cooldown_remaining(upgrade_lane, now) > 0:
            return False
        last = self.state.last_upgrade_probe_at
        if last is None:
            return True
        return now - float(last) >= self.config.upgrade_probe_interval_seconds

    def _probe_upgrade_target(self, now: float) -> str | None:
        resource = self._spin_up_resource(
            self.config.upgrade_to_tiers,
            queues=[self.config.upgrade_queue],
            tier_queues=self._upgrade_tier_queues(),
        )
        try:
            session_name = self.driver.spin_up_worker(
                resource=resource,
                worker_prefix=self.config.workers_prefix,
                queue_name=self.config.upgrade_queue,
                task_id="",
            )
        except Exception as exc:
            self.logger.info("upgrade probe skipped: %s", redact(str(exc)))
            return None
        if session_name:
            self._note_success(self._clock(), session_name)
        return session_name

    def _start_source_stop(
        self,
        source: str,
        task_id: str,
        target: str,
        now: float,
        *,
        acquired: bool,
    ) -> None:
        record = self.state.sessions.setdefault(source, {})
        record["draining"] = True
        self.state.migrations[source] = {
            "state": "STOPPING_SOURCE",
            "source_session": source,
            "old_task_id": task_id,
            "target_session": target,
            "new_task_id": None,
            "started_at": now,
            "stop_requested_at": now,
            "reused_target": not acquired,
        }
        self.api_client.tasks.stop(task=task_id, status_reason="Upgrading GPU tier")

    def _advance_migration(
        self,
        key: str,
        sessions: list[ColabSession],
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        record = self.state.migrations.get(key)
        if not record:
            return []
        state = record.get("state")
        if state == "WAITING_TARGET_ONLINE":
            return self._wait_for_upgrade_target(key, record, managed, now)
        if state == "STOPPING_SOURCE":
            return self._poll_source_stop(key, record, managed, now)
        if state == "CLONED_ENQUEUED":
            return self._clone_and_enqueue(key, record)
        if state == "VERIFYING_TARGET":
            return self._verify_upgrade_cutover(
                key,
                record,
                sessions,
                managed,
                external,
                queues,
                now,
                planned_down,
            )
        return []

    def _wait_for_upgrade_target(
        self,
        key: str,
        record: dict[str, Any],
        managed: list[Any],
        now: float,
    ) -> list[ScalerAction]:
        target = str(record.get("target_session") or "")
        online = {self._session_of(worker): worker for worker in managed}
        worker = online.get(target)
        if worker is not None and _task_id(worker) is None:
            self._start_source_stop(
                str(record["source_session"]),
                str(record["old_task_id"]),
                target,
                now,
                acquired=True,
            )
            return [
                ScalerAction(
                    "UPGRADE_TARGET_READY",
                    session_name=target,
                    task_id=record.get("old_task_id"),
                )
            ]
        if now - float(record.get("started_at") or now) > self.config.boot_grace_seconds:
            self._abandon_migration(key, "upgrade target did not come online")
            return [
                ScalerAction(
                    "UPGRADE_ABORTED",
                    session_name=target,
                    detail="target boot timed out",
                )
            ]
        return []

    def _poll_source_stop(
        self,
        key: str,
        record: dict[str, Any],
        managed: list[Any],
        now: float,
    ) -> list[ScalerAction]:
        task_id = str(record["old_task_id"])
        status = self._task_status(task_id)
        if status == "completed":
            self._abandon_migration(key, "source task completed; not cloning")
            return [
                ScalerAction(
                    "UPGRADE_CANCELLED",
                    task_id=task_id,
                    detail="source task completed",
                )
            ]
        # A stopped status alone is not enough: the worker must have released
        # the task too, so a final checkpoint upload is never truncated.
        source_still_busy = self._source_worker_running(managed, record, task_id)
        if status == "stopped" and not source_still_busy:
            source_task = self._fetch_task(task_id)
            record["parent_artifacts"] = self._parent_artifact_names(source_task, task_id)
            record["state"] = "CLONED_ENQUEUED"
            return self._clone_and_enqueue(key, record, source_task)
        requested = float(record.get("stop_requested_at") or now)
        if now - requested > self.config.upgrade_stop_grace_seconds:
            self._abandon_migration(key, "source task did not stop before grace")
            return [ScalerAction("UPGRADE_ABORTED", task_id=task_id, detail="stop grace elapsed")]
        return []

    def _source_worker_running(
        self,
        managed: list[Any],
        record: dict[str, Any],
        task_id: str,
    ) -> bool:
        source = str(record.get("source_session") or "")
        for worker in managed:
            if self._session_of(worker) == source and _task_id(worker) == task_id:
                return True
        return False

    def _parent_artifact_names(self, source_task: Any, task_id: str) -> list[str]:
        execution = _get(source_task, "execution")
        names = _artifact_keys(_get(execution, "artifacts"))
        if names:
            self.logger.info("parent task %s artifacts: %s", task_id, ", ".join(names))
        else:
            self.logger.warning(
                "parent task %s stopped without artifacts; the clone may not resume training",
                task_id,
            )
        return names

    def _clone_and_enqueue(
        self,
        key: str,
        record: dict[str, Any],
        source_task: Any = None,
    ) -> list[ScalerAction]:
        old_task = str(record["old_task_id"])
        if source_task is None:
            source_task = self._fetch_task(old_task)
        cloned = self.api_client.tasks.clone(task=old_task, new_task_parent=old_task)
        new_task = _clone_task_id(cloned)
        self._restore_org_pip(new_task, source_task)
        self.api_client.tasks.enqueue(task=new_task, queue_name=self.config.upgrade_queue)
        record["new_task_id"] = new_task
        record["state"] = "VERIFYING_TARGET"
        record["verify_started_at"] = self._clock()
        return [
            ScalerAction(
                "UPGRADE_ENQUEUED",
                task_id=new_task,
                queue=self.config.upgrade_queue,
                detail=f"cloned {old_task} without reset",
            )
        ]

    def _verify_upgrade_cutover(
        self,
        key: str,
        record: dict[str, Any],
        sessions: list[ColabSession],
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        new_task = str(record.get("new_task_id") or "")
        status = self._task_status(new_task)
        if status in {"failed", "aborted"}:
            self._abandon_migration(key, f"upgraded task entered {status}")
            return [ScalerAction("UPGRADE_ABORTED", task_id=new_task, detail=status)]
        started = float(record.get("verify_started_at") or record.get("started_at") or now)
        source = str(record["source_session"])
        listed = {session.name for session in sessions}
        target_ok = self._upgrade_target_running(managed, external, new_task, status)
        if target_ok and source not in listed:
            self.state.migrations.pop(key, None)
            return [
                ScalerAction(
                    "UPGRADE_CUTOVER",
                    session_name=source,
                    task_id=new_task,
                    detail="source session already gone",
                )
            ]
        if target_ok and self._source_is_idle(managed, source):
            try:
                actions = self._stop(
                    source,
                    "UPGRADE_CUTOVER",
                    "WOULD_SPIN_DOWN",
                    "upgrade cutover",
                    planned_down,
                    queues=queues,
                )
            except Exception as exc:
                self.logger.error("upgrade cutover stop failed: %s", redact(str(exc)))
                return [
                    ScalerAction(
                        "SPIN_DOWN_FAILED",
                        session_name=source,
                        task_id=new_task,
                        detail=redact(str(exc)),
                    )
                ]
            if any(action.kind == "SPIN_DOWN_UNVERIFIED" for action in actions):
                return actions
            self.state.migrations.pop(key, None)
            actions.append(
                ScalerAction("UPGRADE_CUTOVER", session_name=source, task_id=new_task)
            )
            return actions
        if not target_ok and now - started > self.config.upgrade_verify_seconds:
            self._abandon_migration(key, "upgraded task did not start on the target tier")
            return [ScalerAction("UPGRADE_ABORTED", task_id=new_task, detail="verify timeout")]
        return []

    def _abandon_migration(self, key: str, reason: str) -> None:
        record = self.state.migrations.pop(key, None) or {}
        source = str(record.get("source_session") or key)
        session = self.state.sessions.get(source)
        age_limit = self.config.max_worker_age_hours * 3600
        if session is not None and self._age(source, self._clock()) < age_limit:
            session["draining"] = False
        self.logger.warning("upgrade abandoned for %s: %s", source, reason)

    def _source_is_idle(self, managed: list[Any], session_name: str) -> bool:
        for worker in managed:
            if self._session_of(worker) == session_name:
                return _task_id(worker) is None
        return False

    def _upgrade_capacity_allows_probe(self, sessions: list[ColabSession], now: float) -> bool:
        prefix = self.config.session_prefix
        listed = {session.name for session in sessions if session.name.startswith(prefix)}
        booting = {
            name
            for name, info in self.state.booting.items()
            if now - float(info.get("started_at", now)) <= self.config.boot_grace_seconds
        }
        return len(listed | booting) <= self.config.max_workers

    def _upgrade_tier_queues(self) -> dict[str, list[str]]:
        upgrade_queue = self.config.upgrade_queue
        mapping: dict[str, list[str]] = {}
        for tier in self.config.upgrade_to_tiers:
            configured = list(self.config.tier_queues.get(tier) or [])
            queues = [upgrade_queue]
            queues.extend(name for name in configured if name != upgrade_queue)
            mapping[tier] = queues
        return mapping

    def _upgrade_target_running(
        self,
        managed: list[Any],
        external: list[Any],
        task_id: str,
        status: str,
    ) -> bool:
        if status != "in_progress":
            return False
        for worker in external:
            if _task_id(worker) == task_id:
                return True
        for worker in managed:
            if _task_id(worker) != task_id:
                continue
            tier = self._session_tier(self._session_of(worker))
            if tier not in self.config.upgrade_from_tiers:
                return True
        return False

    def _worker_running(self, managed: list[Any], task_id: str) -> Any:
        for worker in managed:
            if _task_id(worker) == task_id:
                return worker
        return None

    def _fetch_task(self, task_id: str) -> Any:
        try:
            response = self.api_client.tasks.get_by_id(task=task_id)
        except TypeError:
            response = self.api_client.tasks.get_by_id(task_id)
        task = response
        inner = _get(response, "task")
        if inner is not None and not isinstance(inner, str):
            task = inner
        return task

    def _task_status(self, task_id: str) -> str:
        return str(_get(self._fetch_task(task_id), "status") or "").lower()

    def _restore_org_pip(self, new_task: str, source_task: Any) -> None:
        """Cross-worker clones inherit the agent's resolved pip dump; restore org_pip."""
        try:
            org_pip = _org_pip_requirements(source_task)
            if not org_pip:
                return
            requirements = {"pip": org_pip, "org_pip": org_pip}
            setter = getattr(self.api_client.tasks, "set_requirements", None)
            if callable(setter):
                setter(task=new_task, requirements=requirements)
            else:
                editor = getattr(self.api_client.tasks, "edit", None)
                if not callable(editor):
                    return
                editor(task=new_task, script={"requirements": requirements})
            lines = len([line for line in org_pip.splitlines() if line.strip()])
            self.logger.info(
                "restored %d original pip requirement lines on upgraded task %s",
                lines,
                new_task,
            )
        except Exception as exc:
            self.logger.warning(
                "could not restore original pip requirements on %s: %s",
                new_task,
                redact(str(exc)),
            )

    def _clear_booting(self, managed: list[Any]) -> None:
        for worker in managed:
            self.state.booting.pop(self._session_of(worker), None)

    def _pending_count(self, queues: dict[str, Any]) -> int:
        return self._pending_in_queues(queues, set(queues))

    def _pending_in_queues(self, queues: dict[str, Any], names: set[str]) -> int:
        total = 0
        for name, queue in queues.items():
            if name not in names:
                continue
            total += sum(1 for entry in self._entries(queue) if _entry_task_id(entry))
        return total

    def _listened_queues(self, worker: Any) -> list[str]:
        reported = sorted(_queue_names(worker))
        if reported:
            return reported
        session_name = self._session_of(worker)
        stored = (self.state.sessions.get(session_name) or {}).get("queues") or []
        if stored:
            return [str(queue) for queue in stored]
        return list(self.config.queues)

    def _listens_to(self, worker: Any, queue_name: str) -> bool:
        return queue_name in self._listened_queues(worker)

    def _booting_listens(self, session_name: str, queue_name: str) -> bool:
        info = self.state.booting.get(session_name) or {}
        session = self.state.sessions.get(session_name) or {}
        stored = info.get("queues") or session.get("queues") or []
        if stored:
            return queue_name in stored
        return queue_name in self.config.queues

    def _session_tier(self, session_name: str) -> str:
        record = self.state.sessions.get(session_name) or {}
        return str(record.get("tier") or "").upper()

    def _idle_timeout_seconds(self, session_name: str) -> float:
        tier = self._session_tier(session_name)
        minutes = self.config.tier_idle_timeout_minutes.get(tier, self.config.idle_timeout_minutes)
        return float(minutes) * 60.0

    def _keep_warm(self, session_name: str) -> bool:
        tier = self._session_tier(session_name)
        if tier not in self.config.tier_idle_timeout_minutes:
            return False
        return self.config.tier_idle_timeout_minutes[tier] <= 0

    def _observe_task(self, session_name: str, task_id: str, now: float) -> None:
        observed = self.state.task_observations.setdefault(session_name, {})
        if observed.get("task_id") != task_id:
            observed["task_id"] = task_id
            observed["task_started_at"] = now

    def _task_runtime(self, session_name: str, task: Any, now: float) -> float:
        observed = (self.state.task_observations.get(session_name) or {}).get("task_started_at")
        reported = as_timestamp(_get(task, "started"))
        starts = [float(value) for value in (observed, reported) if value is not None]
        if not starts:
            return 0.0
        return max(0.0, now - max(starts))

    def _migration_owned_sessions(self) -> set[str]:
        owned: set[str] = set()
        active = {"WAITING_TARGET_ONLINE", "STOPPING_SOURCE", "CLONED_ENQUEUED", "VERIFYING_TARGET"}
        for record in self.state.migrations.values():
            if record.get("state") not in active:
                continue
            if record.get("source_session"):
                owned.add(str(record["source_session"]))
            if record.get("target_session"):
                owned.add(str(record["target_session"]))
        return owned

    def _oldest_wait(self, queue: Any, now: float) -> float | None:
        if queue is None:
            return None
        waits = []
        for entry in self._entries(queue):
            if not _entry_task_id(entry):
                continue
            added = as_timestamp(_entry_added(entry))
            waits.append(0.0 if added is None else max(0.0, now - added))
        if not waits:
            return None
        return max(waits)

    def _entries(self, queue: Any) -> list[Any]:
        entries = _get(queue, "entries")
        if entries is not None:
            return list(entries)
        queue_id = _get(queue, "id")
        getter = getattr(getattr(self.api_client, "queues", None), "get_by_id", None)
        if not queue_id or getter is None:
            return []
        try:
            full = getter(queue=queue_id)
        except TypeError:
            full = getter(queue_id)
        return list(_get(full, "entries") or [])

    def _task_tags(self, task_id: str) -> list[str]:
        getter = getattr(getattr(self.api_client, "tasks", None), "get_by_id", None)
        if getter is None:
            return []
        try:
            try:
                response = getter(task=task_id)
            except TypeError:
                response = getter(task_id)
        except Exception as exc:
            self.logger.error("cannot read tags for %s: %s", task_id, redact(str(exc)))
            return []
        task = response
        inner = _get(response, "task")
        if inner is not None and not isinstance(inner, str):
            task = inner
        return [str(tag) for tag in (_get(task, "tags") or [])]

    def _age(self, session_name: str, now: float) -> float:
        record = self.state.sessions.get(session_name) or {}
        created = record.get("created_at", record.get("first_seen_at", now))
        return now - float(created)

    def _session_of(self, worker: Any) -> str:
        try:
            return WorkerId(str(_get(worker, "id") or "")).cloud_id
        except ValueError:
            return ""

    def _is_online(self, worker: Any, now: float) -> bool:
        reported = as_timestamp(_get(worker, "last_report_time"))
        if reported is None:
            return False
        return (now - reported) <= self.config.worker_online_timeout_seconds

    def _split_workers(self, workers: list[Any]) -> tuple[list[Any], list[Any]]:
        managed: list[Any] = []
        external: list[Any] = []
        for worker in workers:
            worker_id = str(_get(worker, "id") or "")
            try:
                parsed = WorkerId(worker_id)
            except ValueError:
                external.append(worker)
                continue
            if parsed.prefix == self.config.workers_prefix and parsed.cloud_id:
                managed.append(worker)
            else:
                external.append(worker)
        return managed, external


def _clone_task_id(response: Any) -> str:
    if isinstance(response, str) and response:
        return response
    for name in ("id", "new_task", "task"):
        value = _get(response, name)
        if isinstance(value, str) and value:
            return value
        nested = _get(value, "id")
        if nested:
            return str(nested)
    raise RuntimeError("clone did not return a task id")


def _org_pip_requirements(source_task: Any) -> str:
    """The user-declared pip lines the agent parks in requirements.org_pip."""
    script = _get(source_task, "script")
    requirements = _get(script, "requirements")
    if requirements is None:
        return ""
    if isinstance(requirements, dict):
        org_pip = requirements.get("org_pip")
    else:
        org_pip = _get(requirements, "org_pip")
    if org_pip is None:
        return ""
    if isinstance(org_pip, (list, tuple)):
        text = "\n".join(str(line) for line in org_pip)
    else:
        text = str(org_pip)
    return text.strip()


def _artifact_keys(artifacts: Any) -> list[str]:
    names: list[str] = []
    if isinstance(artifacts, dict):
        for name, value in artifacts.items():
            names.append(str(_get(value, "key") or name))
    elif isinstance(artifacts, (list, tuple)):
        for item in artifacts:
            key = _get(item, "key")
            if key:
                names.append(str(key))
    return names


def as_timestamp(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _task_id(worker: Any) -> str | None:
    task = _get(worker, "task")
    if task is None:
        return None
    if isinstance(task, str):
        return task or None
    ident = _get(task, "id")
    return str(ident) if ident else None


def _entry_task_id(entry: Any) -> str | None:
    task = _get(entry, "task")
    if task is None:
        return None
    if isinstance(task, str):
        return task or None
    ident = _get(task, "id")
    return str(ident) if ident else None


def _entry_added(entry: Any) -> Any:
    return _get(entry, "added")


def _queue_name(queue: Any) -> str:
    if queue is None:
        return ""
    if isinstance(queue, str):
        return queue
    return str(_get(queue, "name") or _get(queue, "id") or "")


def _queue_names(worker: Any) -> set[str]:
    names: set[str] = set()
    for queue in _get(worker, "queues") or []:
        name = _queue_name(queue)
        if name:
            names.add(name)
    return names


def _watches(worker: Any, queue_name: str) -> bool:
    return queue_name in _queue_names(worker)
