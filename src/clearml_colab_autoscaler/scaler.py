"""Multi-priority Colab pool autoscaler.

Decisions are computed from ClearML queues/workers plus ``colab sessions``.
A transient listing error never looks like an empty fleet: the tick is skipped
rather than spinning machines down or treating the account as idle.

Layout: this module owns the reconcile loop and the scheduling decisions.
Persistent state lives in :mod:`.state`, task recovery in :mod:`.recovery`, the
GPU upgrade in :mod:`.upgrade`, admission policy in :mod:`.policy`, and the
non-blocking spin-up engine in :mod:`.spinup`; the scaler inherits those
mixins. Names that used to be defined here are re-exported, so existing imports
keep working.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from clearml.automation.auto_scaler import WorkerId

from .colab_cli import ColabSession, ColabTransientError, ColabUsage

# Re-exported for backward compatibility: these used to live in this module.
# The ``name as name`` form marks them as intentional re-exports.
from .common import ScalerAction as ScalerAction
from .common import _entry_added as _entry_added
from .common import _entry_task_id as _entry_task_id
from .common import _get as _get
from .common import _InflightSpinUp as _InflightSpinUp
from .common import _queue_name as _queue_name
from .common import _queue_names as _queue_names
from .common import _SpinUpResult as _SpinUpResult
from .common import _task_id as _task_id
from .common import _watches as _watches
from .common import as_timestamp as as_timestamp
from .config import ScalerConfig
from .driver import ColabDriver
from .keepalive import KeepaliveManager
from .monitor import PoolMonitor
from .observability import MetricsStore, ObservabilityServer, snapshot_from_pool
from .policy import PREEMPT_REASON as PREEMPT_REASON
from .policy import PolicyMixin
from .recovery import _DYING_WORKER_DEFER_SECONDS as _DYING_WORKER_DEFER_SECONDS
from .recovery import _GHOST_SCAN_INTERVAL_SECONDS as _GHOST_SCAN_INTERVAL_SECONDS
from .recovery import _STOP_RACE_WINDOW_SECONDS as _STOP_RACE_WINDOW_SECONDS
from .recovery import OrphanRecoveryMixin
from .recovery import _artifact_keys as _artifact_keys
from .recovery import _clone_task_id as _clone_task_id
from .recovery import _org_pip_requirements as _org_pip_requirements
from .redact import redact
from .spinup import AsyncSpinUpMixin
from .state import ScalerState as ScalerState
from .upgrade import UpgradeMixin
from .usage import UsageMixin
from .webhooks import WebhookAlerter

logger = logging.getLogger("clearml_colab_autoscaler.scaler")


class ColabPoolScaler(OrphanRecoveryMixin, UpgradeMixin, AsyncSpinUpMixin, UsageMixin, PolicyMixin):
    """Reconcile ClearML demand with a capped pool of managed Colab sessions."""

    # Declared so the mixins in recovery, upgrade, and spin-up can be checked
    # without importing this module's body (which imports them).
    config: ScalerConfig
    driver: ColabDriver
    api_client: Any
    keepalive: KeepaliveManager
    dry_run: bool
    logger: logging.Logger
    state: ScalerState
    _clock: Callable[[], float]
    _last_ghost_scan: float
    _orphan_query_this_tick: bool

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
        self._async_spin_up = bool(config.async_spin_up) if async_spin_up is None else async_spin_up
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
        self._observability: ObservabilityServer | MetricsStore | None = None
        self._webhooks: WebhookAlerter | None = None
        self.driver.set_scaler(self)

    def attach_observability(self, server: ObservabilityServer | MetricsStore) -> None:
        """Publish a snapshot after every tick to this store (and its server)."""
        self._observability = server

    def _metrics_store(self) -> MetricsStore:
        """The store behind whatever is attached; a bare store stands in for a server."""
        target = self._observability
        if isinstance(target, ObservabilityServer):
            return target.store
        assert isinstance(target, MetricsStore), "no metrics store attached"
        return target

    def attach_webhooks(self, alerter: WebhookAlerter) -> None:
        """Forward selected events to this alerter after every tick."""
        self._webhooks = alerter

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
        server = self._observability
        if isinstance(server, ObservabilityServer):
            server.stop()

    def _flush_monitor_logs(self) -> None:
        if self.config.enable_monitor and self.config.monitor_forward_logs and not self.dry_run:
            self.monitor.flush_logs()

    def tick(self) -> list[ScalerAction]:
        now = self._clock()
        started = time.monotonic()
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
            self._publish(colab_ok=False)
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
        try:
            workers = self._fetch_workers()
            online = [worker for worker in workers if self._is_online(worker, now)]
            managed, external = self._split_workers(online)
            self._clear_booting(managed)
            self._track_presence(sessions, managed, now)
            queues = self._load_queues()
        except Exception:
            # ClearML could not be queried: report it before the tick aborts.
            self._publish(clearml_ok=False)
            raise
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
        monitor_alerts: list[dict[str, str]] = []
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
                monitor_alerts = list(self.state.telemetry.get("alerts") or [])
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
        self._publish(
            clearml_ok=True,
            colab_ok=True,
            duration=time.monotonic() - started,
            sessions=sessions,
            managed=managed,
            external=external,
            queues=queues,
            actions=actions,
        )
        if self._webhooks is not None:
            self._webhooks.forward_tick(
                actions,
                self.state,
                monitor_alerts=monitor_alerts,
                min_cu_balance=float(self.config.min_cu_balance),
                accounts_total=self._accounts_total(),
            )
        return actions

    def _publish(
        self,
        *,
        clearml_ok: bool | None = None,
        colab_ok: bool = True,
        duration: float | None = None,
        sessions: list[ColabSession] | None = None,
        managed: list[Any] | None = None,
        external: list[Any] | None = None,
        queues: dict[str, Any] | None = None,
        actions: list[ScalerAction] | None = None,
    ) -> None:
        """Record health and counters for /healthz and /metrics when attached."""
        if self._observability is None:
            return
        snapshot = None
        if sessions is not None:
            snapshot = snapshot_from_pool(
                state=self.state,
                sessions=sessions,
                managed=managed or [],
                external=external or [],
                queues=queues or {},
                accounts_total=self._accounts_total(),
                session_prefix=self.config.session_prefix,
            )
            snapshot.last_tick_duration_seconds = duration
            snapshot.clearml_ok = clearml_ok
        self._metrics_store().record(
            snapshot,
            spin_ups=self._spin_up_counts(actions),
            recoveries=self._recovery_counts(actions),
            colab_ok=colab_ok,
            clearml_ok=clearml_ok,
        )

    def _accounts_total(self) -> int:
        names = getattr(self.driver, "account_names", None)
        return len(names()) if callable(names) else 1

    def _spin_up_counts(self, actions: list[ScalerAction] | None) -> list[tuple[str, str, str]]:
        """``(account, tier, result)`` for every spin-up outcome in this tick."""
        counted: list[tuple[str, str, str]] = []
        for action in actions or ():
            if action.kind == "SPIN_UP":
                record = self.state.sessions.get(action.session_name or "") or {}
                counted.append(
                    (
                        str(record.get("account") or "default"),
                        str(record.get("tier") or "unknown").upper(),
                        "success",
                    )
                )
            elif action.kind == "SPIN_UP_FAILED":
                # No runtime came up, so there is no session to read the tier
                # from; the pool's tiers are the closest truthful label.
                pool = self.config.pool_for_queue(action.queue or "")
                tiers = pool.tiers if pool is not None else []
                counted.append(("unknown", "/".join(str(tier).upper() for tier in tiers), "failed"))
        return counted

    def _recovery_counts(self, actions: list[ScalerAction] | None) -> list[str]:
        counted: list[str] = []
        recovered = self.state.recovered_orphans
        for action in actions or ():
            if action.kind == "ORPHAN_RECOVERY_CAP_REACHED":
                counted.append("capped")
            elif action.kind == "RECOVER_ORPHAN_TASK":
                new_task = str(action.task_id or "")
                cloned = any(
                    parent != new_task and entry.get("new_task_id") == new_task
                    for parent, entry in recovered.items()
                )
                counted.append("clone" if cloned else "reset")
        return counted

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
                    "pool": (self.state.booting.get(session.name) or {}).get("pool"),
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
        for name in self.config.all_queues():
            queue = by_name.get(name)
            if queue is None:
                self.logger.warning("configured queue %s was not returned by ClearML", name)
                continue
            resolved[name] = queue
        return resolved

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
        idle_candidates: list[tuple[float, str, Any]] = []
        for session in sessions:
            name = session.name
            if not name.startswith(self.config.session_prefix) or name in planned_down:
                continue
            worker = by_session.get(name)
            if worker is None:
                continue
            record = self.state.sessions.setdefault(name, {})
            if not record.get("pool"):
                # Adopted without state: the pool owns a listened queue.
                pool = self._pool_name_for(
                    list(self._listened_queues(worker)), record.get("tier", "")
                )
                if pool:
                    record["pool"] = pool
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
        for queue_name in self.config.all_queues():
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

    def _note_success(
        self, now: float, session_name: str, metadata: dict[str, Any] | None = None
    ) -> None:
        if not metadata:
            if hasattr(self.driver, "session_metadata"):
                metadata = self.driver.session_metadata(session_name)
            else:
                metadata = self.driver.last_metadata or {}
        metadata = metadata or {}
        queues = list(metadata.get("queues") or self.config.all_queues())
        tier = str(metadata.get("tier") or "")
        pool_name = metadata.get("pool") or self._pool_name_for(queues, tier)
        self.state.booting[session_name] = {
            "started_at": now,
            "queues": queues,
            "tier": tier,
            "pool": pool_name,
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
        record["pool"] = pool_name
        account = str(metadata.get("account") or "default")
        record["account"] = account
        self.state.booting[session_name]["account"] = account

    def _monitor_due(self, now: float) -> bool:
        last = self.state.last_monitor_at
        if last is None:
            return True
        return now - float(last) >= self.config.monitor_interval_seconds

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
        return any(_task_id(worker) is None and _watches(worker, queue_name) for worker in external)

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
        known = set(self.config.all_queues()) | set(self.config.preemptible_queues)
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
                "tick summary dry_run=%s sessions=unknown managed=unknown active_gpu=unknown "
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
        active_tpu = sum(1 for session in sessions if session.is_tpu)
        active_gpu = len(sessions) - active_tpu
        self.logger.info(
            "tick summary dry_run=%s sessions=%s managed=%s active_gpu=%s active_tpu=%s "
            "inflight=%s online_managed=%s online_external=%s pending=%s actions=%s",
            self.dry_run,
            len(sessions),
            len(managed_sessions),
            active_gpu,
            active_tpu,
            len(self.inflight_lanes()),
            len(managed),
            len(external),
            self._pending_count(queues),
            len(actions),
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
        return self.config.all_queues()

    def _listens_to(self, worker: Any, queue_name: str) -> bool:
        return queue_name in self._listened_queues(worker)

    def _booting_listens(self, session_name: str, queue_name: str) -> bool:
        info = self.state.booting.get(session_name) or {}
        session = self.state.sessions.get(session_name) or {}
        stored = info.get("queues") or session.get("queues") or []
        if stored:
            return queue_name in stored
        return queue_name in self.config.all_queues()

    def _session_tier(self, session_name: str) -> str:
        record = self.state.sessions.get(session_name) or {}
        return str(record.get("tier") or "").upper()

    def _idle_timeout_seconds(self, session_name: str) -> float:
        minutes = self.config.effective_idle_timeout_minutes(self._session_pool(session_name))
        return float(minutes) * 60.0

    def _keep_warm(self, session_name: str) -> bool:
        return self.config.is_keep_warm(self._session_pool(session_name))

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
