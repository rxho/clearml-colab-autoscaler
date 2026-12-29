"""Lossless GPU upgrade: acquire the larger runtime first, then hand the task over.

``ColabPoolScaler`` inherits :class:`UpgradeMixin`; the methods are typed against
the scaler and only run on its instances.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .colab_cli import ColabSession, is_tpu_tier
from .common import ScalerAction, _get, _task_id, _watches
from .recovery import _artifact_keys, _clone_task_id
from .redact import redact

if TYPE_CHECKING:
    from .scaler import ColabPoolScaler


class UpgradeMixin:
    """Acquire-first GPU upgrade state machine."""

    def _reconcile_upgrades(
        self: ColabPoolScaler,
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
                self._advance_migration(key, sessions, managed, external, queues, now, planned_down)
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

    def _upgrade_candidate(
        self: ColabPoolScaler, managed: list[Any], now: float
    ) -> tuple[str, str] | None:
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

    def _reusable_upgrade_target(
        self: ColabPoolScaler, managed: list[Any], external: list[Any]
    ) -> str | None:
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

    def _upgrade_probe_allowed(self: ColabPoolScaler, now: float) -> bool:
        upgrade_lane = ",".join(str(tier) for tier in self.config.upgrade_to_tiers)
        if self._lane_cooldown_remaining(upgrade_lane, now) > 0:
            return False
        last = self.state.last_upgrade_probe_at
        if last is None:
            return True
        return now - float(last) >= self.config.upgrade_probe_interval_seconds

    def _probe_upgrade_target(self: ColabPoolScaler, now: float) -> str | None:
        tier_queues = self._upgrade_tier_queues()
        # The target listens to the upgrade queue first, then to every queue
        # of the pools whose tiers include it, so it is never idle by design.
        queues = self._upgrade_resource_queues()
        owners = [
            pool
            for pool in self.config.pools
            if all(tier in pool.tiers for tier in self.config.upgrade_to_tiers)
        ]
        # The upgrade worker belongs to a pool only when exactly one offers
        # the target tier; otherwise it is counted against no pool cap.
        pool = owners[0] if len(owners) == 1 else None
        resource = self._spin_up_resource(
            self.config.upgrade_to_tiers,
            pool,
            queues=queues,
            tier_queues=tier_queues,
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
            getter = getattr(self.driver, "session_metadata", None)
            metadata = dict(getter(session_name) or {}) if getter else {}
            # The probe's own request says what the worker was built for.
            metadata.setdefault("pool", resource["pool_name"])
            self._note_success(self._clock(), session_name, metadata)
        return session_name

    def _start_source_stop(
        self: ColabPoolScaler,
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
        self: ColabPoolScaler,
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
        self: ColabPoolScaler,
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
        self: ColabPoolScaler,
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
        self: ColabPoolScaler,
        managed: list[Any],
        record: dict[str, Any],
        task_id: str,
    ) -> bool:
        source = str(record.get("source_session") or "")
        for worker in managed:
            if self._session_of(worker) == source and _task_id(worker) == task_id:
                return True
        return False

    def _parent_artifact_names(self: ColabPoolScaler, source_task: Any, task_id: str) -> list[str]:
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
        self: ColabPoolScaler,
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
        self: ColabPoolScaler,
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
            actions.append(ScalerAction("UPGRADE_CUTOVER", session_name=source, task_id=new_task))
            return actions
        if not target_ok and now - started > self.config.upgrade_verify_seconds:
            self._abandon_migration(key, "upgraded task did not start on the target tier")
            return [ScalerAction("UPGRADE_ABORTED", task_id=new_task, detail="verify timeout")]
        return []

    def _abandon_migration(self: ColabPoolScaler, key: str, reason: str) -> None:
        record = self.state.migrations.pop(key, None) or {}
        source = str(record.get("source_session") or key)
        session = self.state.sessions.get(source)
        age_limit = self.config.max_worker_age_hours * 3600
        if session is not None and self._age(source, self._clock()) < age_limit:
            session["draining"] = False
        self.logger.warning("upgrade abandoned for %s: %s", source, reason)

    def _source_is_idle(self: ColabPoolScaler, managed: list[Any], session_name: str) -> bool:
        for worker in managed:
            if self._session_of(worker) == session_name:
                return _task_id(worker) is None
        return False

    def _upgrade_capacity_allows_probe(
        self: ColabPoolScaler, sessions: list[ColabSession], now: float
    ) -> bool:
        prefix = self.config.session_prefix
        listed = {session.name for session in sessions if session.name.startswith(prefix)}
        booting = {
            name
            for name, info in self.state.booting.items()
            if now - float(info.get("started_at", now)) <= self.config.boot_grace_seconds
        }
        return len(listed | booting) <= self.config.max_workers

    def _upgrade_tier_queues(self: ColabPoolScaler) -> dict[str, list[str]]:
        """Queues per upgrade target tier: the upgrade queue, then pool queues."""
        upgrade_queue = self.config.upgrade_queue
        mapping: dict[str, list[str]] = {}
        for tier in self.config.upgrade_to_tiers:
            queues = [upgrade_queue]
            for pool in self.config.pools:
                if tier.upper() in pool.tiers:
                    queues.extend(name for name in pool.worker_queues() if name not in queues)
            mapping[tier] = queues
        return mapping

    def _upgrade_resource_queues(self: ColabPoolScaler) -> list[str]:
        """Every queue any upgrade target listens to, in target order."""
        queues: list[str] = []
        for tier_queues in self._upgrade_tier_queues().values():
            queues.extend(name for name in tier_queues if name not in queues)
        return queues

    def _upgrade_target_running(
        self: ColabPoolScaler,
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

    def _worker_running(self: ColabPoolScaler, managed: list[Any], task_id: str) -> Any:
        for worker in managed:
            if _task_id(worker) == task_id:
                return worker
        return None

    def _fetch_task(self: ColabPoolScaler, task_id: str) -> Any:
        try:
            response = self.api_client.tasks.get_by_id(task=task_id)
        except TypeError:
            response = self.api_client.tasks.get_by_id(task_id)
        task = response
        inner = _get(response, "task")
        if inner is not None and not isinstance(inner, str):
            task = inner
        return task

    def _task_status(self: ColabPoolScaler, task_id: str) -> str:
        return str(_get(self._fetch_task(task_id), "status") or "").lower()
