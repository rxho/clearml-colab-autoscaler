"""Multi-priority Colab pool autoscaler.

Decisions are computed from ClearML queues/workers plus ``colab sessions``.
A transient listing error never looks like an empty fleet: the tick is skipped
rather than spinning machines down or treating the account as idle.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from clearml.automation.auto_scaler import WorkerId

from .colab_cli import ColabSession, ColabTransientError
from .config import ScalerConfig
from .driver import ColabDriver
from .keepalive import KeepaliveManager
from .redact import redact

logger = logging.getLogger("clearml_colab_autoscaler.scaler")

PREEMPT_REASON = "Preempted by higher-priority queue"
_BACKOFF_CAP_SECONDS = 900.0


@dataclass(frozen=True)
class ScalerAction:
    kind: str
    session_name: str | None = None
    queue: str | None = None
    task_id: str | None = None
    detail: str = ""


class ScalerState:
    """Small JSON file so idle timers and creation times survive a restart."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.sessions: dict[str, dict[str, Any]] = {}
        self.booting: dict[str, dict[str, Any]] = {}
        self.last_spin_attempt_at: float | None = None
        self.consecutive_alloc_failures: int = 0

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
        self.last_spin_attempt_at = raw.get("last_spin_attempt_at")
        self.consecutive_alloc_failures = int(raw.get("consecutive_alloc_failures") or 0)

    def save(self) -> None:
        payload = {
            "sessions": self.sessions,
            "booting": self.booting,
            "last_spin_attempt_at": self.last_spin_attempt_at,
            "consecutive_alloc_failures": self.consecutive_alloc_failures,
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
    ) -> None:
        self.config = config
        self.driver = driver
        self.api_client = api_client
        self.keepalive = keepalive or driver.keepalive_manager
        self.dry_run = dry_run
        self._clock = clock or time.time
        self.logger = logger
        self.state = ScalerState(config.state_path)
        self.state.load()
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

    def tick(self) -> list[ScalerAction]:
        now = self._clock()
        actions: list[ScalerAction] = []
        try:
            sessions = self.driver.cli.list_sessions()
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
            return actions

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

        actions.extend(self._recover_orphans(sessions, managed, now, planned_down))
        actions.extend(self._forget_missing(sessions))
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
            actions.append(
                self._stop(
                    session.name,
                    "SPIN_DOWN",
                    "WOULD_SPIN_DOWN",
                    detail,
                    planned_down,
                )
            )
        return actions

    def _forget_missing(self, sessions: list[ColabSession]) -> list[ScalerAction]:
        listed = {session.name for session in sessions}
        actions: list[ScalerAction] = []
        for name in list(self.state.sessions):
            if name in listed or not name.startswith(self.config.session_prefix):
                continue
            if not self.dry_run:
                self.keepalive.stop(name)
                self.state.sessions.pop(name, None)
                self.state.booting.pop(name, None)
            actions.append(
                ScalerAction(
                    "SESSION_GONE",
                    session_name=name,
                    detail="removed local state; session is already absent from colab sessions",
                )
            )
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
            if _task_id(worker) is not None:
                record["idle_since"] = None
                continue
            if record.get("draining"):
                actions.append(
                    self._stop(
                        name,
                        "SPIN_DOWN",
                        "WOULD_SPIN_DOWN",
                        "draining worker is idle; stopping immediately",
                        planned_down,
                    )
                )
                continue
            if record.get("idle_since") is None:
                record["idle_since"] = now
            idle_candidates.append((float(record["idle_since"]), name))

        pending = self._pending_count(queues)
        still_idle = [item for item in idle_candidates if item[1] not in planned_down]
        excess = max(0, len(still_idle) - pending)
        if excess == 0:
            return actions
        still_idle.sort()
        stopped = 0
        timeout = self.config.idle_timeout_minutes * 60
        for idle_since, name in still_idle:
            if stopped >= excess:
                break
            if now - idle_since < timeout:
                continue
            actions.append(
                self._stop(
                    name,
                    "SPIN_DOWN",
                    "WOULD_SPIN_DOWN",
                    "idle timeout elapsed and idle workers exceed pending tasks",
                    planned_down,
                )
            )
            stopped += 1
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
        supply = len(booting) + len(idle_managed)
        needed = max(0, len(eligible) - supply)
        occupied = self._occupied(sessions, booting, planned_down)
        slots = self.config.max_workers - len(occupied)
        actions: list[ScalerAction] = []
        if needed > 0 and slots > 0:
            actions.extend(self._maybe_spin_up(eligible, now))
            return actions
        if needed > 0 and slots <= 0:
            actions.extend(self._maybe_preempt(managed, external, queues, now, planned_down))
        return actions

    def _maybe_spin_up(
        self,
        eligible: list[tuple[str, str, float]],
        now: float,
    ) -> list[ScalerAction]:
        remaining = self._cooldown_remaining(now)
        queue_name = eligible[0][0]
        if remaining > 0:
            return [
                ScalerAction(
                    "SKIP_COOLDOWN",
                    queue=queue_name,
                    detail=f"spin-up cooldown {remaining:.1f}s remaining",
                )
            ]
        detail = (
            f"queues={','.join(self.config.queues)} "
            f"demand={len(eligible)} first_queue={queue_name}"
        )
        if self.dry_run:
            return [ScalerAction("WOULD_SPIN_UP", queue=queue_name, detail=detail)]
        self.state.last_spin_attempt_at = now
        resource = {
            "tier_fallback": list(self.config.tier_fallback),
            "queues": list(self.config.queues),
            "resource_name": self.config.resource_name,
            "high_mem_tiers": list(self.config.high_mem_tiers),
            "max_account_l4": self.config.max_account_l4,
        }
        try:
            session_name = self.driver.spin_up_worker(
                resource=resource,
                worker_prefix=self.config.workers_prefix,
                queue_name=self.config.queues[0],
                task_id="",
            )
        except ColabTransientError as exc:
            self.logger.error("spin up aborted by transient colab error: %s", redact(str(exc)))
            return [
                ScalerAction(
                    "SPIN_UP_ABORTED",
                    queue=queue_name,
                    detail=redact(str(exc)),
                )
            ]
        except Exception as exc:
            self._note_failure()
            self.logger.error("spin up failed: %s", redact(str(exc)))
            return [ScalerAction("SPIN_UP_FAILED", queue=queue_name, detail=redact(str(exc)))]
        if not session_name:
            self._note_failure()
            return [
                ScalerAction(
                    "SPIN_UP_FAILED",
                    queue=queue_name,
                    detail="all tiers failed allocation",
                )
            ]
        self._note_success(now, session_name)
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
    ) -> ScalerAction:
        if self.dry_run:
            planned_down.add(session_name)
            return ScalerAction(dry_kind, session_name=session_name, detail=detail)
        try:
            self.driver.spin_down_worker(session_name)
        except Exception as exc:
            self.logger.error("spin down %s failed: %s", session_name, redact(str(exc)))
            return ScalerAction(
                "SPIN_DOWN_FAILED",
                session_name=session_name,
                detail=redact(str(exc)),
            )
        if not getattr(self.driver, "last_stop_verified", False):
            return ScalerAction(
                "SPIN_DOWN_UNVERIFIED",
                session_name=session_name,
                detail=detail + "; stop not confirmed, keeping local state",
            )
        planned_down.add(session_name)
        self.state.sessions.pop(session_name, None)
        self.state.booting.pop(session_name, None)
        return ScalerAction(live_kind, session_name=session_name, detail=detail)

    def _note_success(self, now: float, session_name: str) -> None:
        self.state.consecutive_alloc_failures = 0
        self.state.last_spin_attempt_at = now
        metadata = self.driver.last_metadata or {}
        self.state.booting[session_name] = {"started_at": now}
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
        record["worker_id"] = metadata.get("worker_id", "")
        record["draining"] = False

    def _note_failure(self) -> None:
        self.state.consecutive_alloc_failures += 1

    def _cooldown_remaining(self, now: float) -> float:
        last = self.state.last_spin_attempt_at
        if last is None:
            return 0.0
        failures = self.state.consecutive_alloc_failures
        delay = float(self.config.spin_up_cooldown_seconds)
        if failures:
            delay = min(delay * (2**failures), _BACKOFF_CAP_SECONDS)
        return max(0.0, delay - (now - last))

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
        if self._idle_managed(managed, planned_down):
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
                "online_managed=%s online_external=%s pending=unknown actions=%s",
                self.dry_run,
                len(managed),
                len(external),
                len(actions),
            )
            return
        prefix = self.config.session_prefix
        managed_sessions = [session for session in sessions if session.name.startswith(prefix)]
        active_l4 = sum(1 for session in sessions if session.hardware.strip().upper() == "L4")
        self.logger.info(
            "tick summary dry_run=%s sessions=%s managed=%s active_l4=%s "
            "online_managed=%s online_external=%s pending=%s actions=%s",
            self.dry_run,
            len(sessions),
            len(managed_sessions),
            active_l4,
            len(managed),
            len(external),
            self._pending_count(queues),
            len(actions),
        )

    def _clear_booting(self, managed: list[Any]) -> None:
        for worker in managed:
            self.state.booting.pop(self._session_of(worker), None)

    def _pending_count(self, queues: dict[str, Any]) -> int:
        total = 0
        for queue in queues.values():
            total += sum(1 for entry in self._entries(queue) if _entry_task_id(entry))
        return total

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
