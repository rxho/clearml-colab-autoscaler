"""Orphan and ghost-worker task recovery.

One routine recovers a task stranded by a lost worker, whether the worker was
just stopped by the scaler (the shutdown race) or vanished from both Colab and
ClearML (a ghost). ``ColabPoolScaler`` inherits :class:`OrphanRecoveryMixin`;
the methods are typed against the scaler and only run on its instances.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .colab_cli import ColabSession
from .common import ScalerAction, _get
from .monitor import _unwrap_list
from .redact import redact

if TYPE_CHECKING:
    from .scaler import ColabPoolScaler


_STOP_RACE_WINDOW_SECONDS = 90.0


# A dying agent inside a terminating VM can poll the queue one last time. Never
# hand it a freshly re-enqueued task before this much of the race window passed.
_DYING_WORKER_DEFER_SECONDS = 60.0


_GHOST_SCAN_INTERVAL_SECONDS = 30.0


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


class OrphanRecoveryMixin:
    """Task recovery shared by the shutdown race and the ghost-worker sweep."""

    def _register_stopped_worker(
        self: ColabPoolScaler, session_name: str, record: dict[str, Any]
    ) -> str:
        """Remember the dead worker's id so its last dequeue can be recovered."""
        worker_id = str(record.get("worker_id") or "") or self._fallback_worker_id(
            session_name, record
        )
        if not worker_id:
            return ""
        self.state.recently_stopped_workers[worker_id] = {
            "session_name": session_name,
            "stopped_at": self._clock(),
            "queues": list(record.get("queues") or self.config.all_queues()),
            "pool": record.get("pool"),
        }
        return worker_id

    def _fallback_worker_id(
        self: ColabPoolScaler, session_name: str, record: dict[str, Any]
    ) -> str:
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
        self: ColabPoolScaler,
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
        for migration_record in self.state.migrations.values():
            migrated.add(str(migration_record.get("old_task_id") or ""))
            migrated.add(str(migration_record.get("new_task_id") or ""))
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
                target = dict(record)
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
                target = dict(self.state.sessions.get(session_name) or {})
                target.setdefault("session_name", session_name)
                target.setdefault("queues", list(self.config.all_queues()))
                ghosts[task_id] = first_seen
            else:
                continue
            action = self._recover_orphan_task(task, task_id, last_worker, target, queues, now)
            if action is not None:
                actions.append(action)
                ghosts.pop(task_id, None)
        if can_sweep_ghosts:
            self.state.ghost_tasks = ghosts
        return actions

    def _lineage_attempt(self: ColabPoolScaler, task_id: str) -> tuple[int, str]:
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
        self: ColabPoolScaler,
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

    def _sweep_ghost_workers(
        self: ColabPoolScaler,
        sessions: list[ColabSession],
        managed: list[Any],
        queues: dict[str, Any],
        now: float,
    ) -> list[ScalerAction]:
        """Scan for tasks bound to a managed worker that no longer exists."""
        return self._recover_stopped_worker_tasks(queues, now, sessions, managed, sweep=True)

    def _orphan_target_queue(
        self: ColabPoolScaler,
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
        watched = self.config.all_queues()
        for queue_name in watched:
            if queue_name != self.config.upgrade_queue:
                return queue_name
        return watched[0]

    def _restore_org_pip(self: ColabPoolScaler, new_task: str, source_task: Any) -> None:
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

    def _recover_orphans(
        self: ColabPoolScaler,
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
        self: ColabPoolScaler,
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
