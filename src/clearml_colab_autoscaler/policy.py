"""Scheduling policy for pool capacity, balance floors, lanes, and preemption.

``ColabPoolScaler`` inherits :class:`PolicyMixin`. This module contains the
admission decisions made after queue demand is known; the reconcile loop and
worker lifecycle remain in :mod:`.scaler`. Methods are typed against the scaler
and only run on its instances, which keeps the import graph acyclic.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import TYPE_CHECKING, Any

from .colab_cli import ColabSession, ColabTransientError
from .common import ScalerAction, _InflightSpinUp, _task_id
from .config import PoolConfig
from .redact import redact

if TYPE_CHECKING:
    from .scaler import ColabPoolScaler

PREEMPT_REASON = "Preempted by higher-priority queue"


class PolicyMixin:
    """Admission policy for pools, allocation lanes, and preemption."""

    def _scale_or_preempt(
        self: ColabPoolScaler,
        eligible: list[tuple[str, str, float]],
        sessions: list[ColabSession],
        managed: list[Any],
        external: list[Any],
        queues: dict[str, Any],
        now: float,
        planned_down: set[str],
    ) -> list[ScalerAction]:
        """Meet uncovered demand within global and per-pool capacity."""
        if not eligible:
            return []
        booting = self._booting_names(sessions, managed, now, planned_down)
        idle_managed = self._idle_managed(managed, planned_down)
        occupied = self._occupied(sessions, booting, planned_down)
        active_inflight = self.inflight_lanes()
        slots = self.config.max_workers - len(occupied) - len(active_inflight)
        pool_busy: Counter[str] = Counter()
        for name in occupied:
            pool_name = self._session_pool(name)
            if pool_name:
                pool_busy[pool_name] += 1
        for lane in active_inflight:
            pool_busy[lane] += 1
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
            pool = self.config.pool_by_name(lane)
            cap = pool.max_workers if pool is not None else None
            if cap is not None and pool_busy[lane] >= cap:
                # A full pool does not consume another pool's available slot.
                actions.append(
                    ScalerAction(
                        "POOL_FULL",
                        queue=queue_name,
                        detail=f"pool {lane} already runs its max_workers {cap}",
                    )
                )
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
                pool_busy[lane] += 1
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

    def _known_account_balances(self: ColabPoolScaler) -> dict[str, float]:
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

    def _account_balances(self: ColabPoolScaler) -> dict[str, float]:
        """Per-account balances, only when every configured account reported."""
        if not getattr(self.driver, "is_multi_account", False):
            return {}
        names = set(getattr(self.driver, "account_names", lambda: [])())
        known = self._known_account_balances()
        if not names or not names <= set(known):
            return {}
        return known

    def _session_pool(self: ColabPoolScaler, session_name: str) -> str | None:
        """Return the pool recorded when the session was allocated or adopted."""
        for source in (self.state.sessions, self.state.booting):
            record = source.get(session_name)
            if record and record.get("pool"):
                return str(record["pool"])
        return None

    def _pool_name_for(self: ColabPoolScaler, queues: list[str], tier: str) -> str | None:
        """Name the pool a worker of ``tier`` listening to ``queues`` serves.

        A worker's first non-upgrade queue is its own pool's. An upgrade
        target starts at the upgrade queue and belongs to a pool only when
        exactly one offers the tier.
        """
        head = next((q for q in queues if q != self.config.upgrade_queue), "")
        if owner := self.config.pool_for_queue(head):
            return owner.name
        owners = [pool.name for pool in self.config.pools if any(q in pool.queues for q in queues)]
        if len(owners) == 1:
            return owners[0]
        by_tier = [pool.name for pool in self.config.pools if tier.upper() in pool.tiers]
        return by_tier[0] if len(by_tier) == 1 else None

    def _spin_up_resource(
        self: ColabPoolScaler,
        tiers: list[str],
        pool: PoolConfig | None = None,
        *,
        queues: list[str] | None = None,
        tier_queues: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        """Build driver hints; explicit queue lists override the pool defaults."""
        if queues is None:
            queues = pool.worker_queues() if pool is not None else []
        if tier_queues is None:
            tier_queues = (
                {tier.upper(): self.config.worker_queues_for_pool(pool, tier) for tier in tiers}
                if pool is not None
                else {}
            )
        return {
            "tier_fallback": list(tiers),
            "tier_queues": dict(tier_queues),
            "queues": list(queues),
            "pool_name": pool.name if pool is not None else None,
            "resource_name": self.config.resource_name,
            "tpu_resource_name": self.config.tpu_resource_name,
            "high_mem_tiers": list(self.config.high_mem_tiers),
            "tier_limits": dict(self.config.tier_limits),
            "max_account_gpu": self.config.max_account_gpu,
            "max_account_tpu": self.config.max_account_tpu,
            "account_balances": self._known_account_balances(),
            "min_cu_balance": float(self.config.min_cu_balance),
            "tier_min_cu_balance": {
                tier.upper(): self.config.effective_min_cu_balance(tier, pool) for tier in tiers
            },
            "account_selection_policy": self.config.account_selection_policy,
        }

    def _maybe_spin_up(
        self: ColabPoolScaler,
        eligible: list[tuple[str, str, float]],
        now: float,
    ) -> list[ScalerAction]:
        """Start one allocation after lane cooldown and balance admission."""
        queue_name = eligible[0][0]
        pool = self.config.pool_for_queue(queue_name)
        if pool is None:
            return [
                ScalerAction(
                    "SPIN_UP_FAILED",
                    queue=queue_name,
                    detail="no pool owns this queue",
                )
            ]
        lane = pool.name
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
        watched = ",".join(pool.worker_queues())
        detail = f"queues={watched} demand={len(eligible)} first_queue={queue_name}"
        if self.dry_run:
            return [ScalerAction("WOULD_SPIN_UP", queue=queue_name, detail=detail)]
        tiers, guard = self._apply_balance_guard(queue_name, list(pool.tiers), pool)
        if guard is not None:
            return [guard]
        self._mark_lane_attempt(lane, check_at)
        resource = self._spin_up_resource(tiers, pool)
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
                ScalerAction("SPIN_UP_STARTED", queue=queue_name, detail=f"lane={lane} {detail}")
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
        self: ColabPoolScaler,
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

    def _preempt_task(self: ColabPoolScaler, task_id: str, queue_name: str) -> None:
        """Stop and requeue a task without deleting its artifacts or models."""
        self.api_client.tasks.stop(task=task_id, status_reason=PREEMPT_REASON)
        self.api_client.tasks.reset(
            task=task_id,
            clear_all=False,
            delete_external_artifacts=False,
            delete_output_models=False,
        )
        self.api_client.tasks.enqueue(task=task_id, queue_name=queue_name)

    def _queue_lane(self: ColabPoolScaler, queue_name: str) -> str:
        """Return the owning pool name used for backoff and in-flight tracking."""
        pool = self.config.pool_for_queue(queue_name)
        return pool.name if pool is not None else queue_name

    def _lane_record(self: ColabPoolScaler, lane: str) -> dict[str, Any]:
        record = self.state.lane_backoff.get(lane)
        if not isinstance(record, dict):
            record = {}
            self.state.lane_backoff[lane] = record
        record.setdefault("last_spin_attempt_at", None)
        record.setdefault("consecutive_alloc_failures", 0)
        record.setdefault("last_attempt_transient", False)
        return record

    def _mark_lane_attempt(self: ColabPoolScaler, lane: str, now: float) -> None:
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        record["last_attempt_transient"] = False

    def _mark_lane_transient(self: ColabPoolScaler, lane: str, now: float) -> None:
        """Base cooldown only. A TLS blip must not double the lane's failure count."""
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        record["last_attempt_transient"] = True

    def _note_lane_failure(self: ColabPoolScaler, lane: str, now: float) -> None:
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        failures = int(record.get("consecutive_alloc_failures") or 0) + 1
        record["consecutive_alloc_failures"] = failures
        record["last_attempt_transient"] = False

    def _note_lane_success(self: ColabPoolScaler, lane: str, now: float) -> None:
        record = self._lane_record(lane)
        record["last_spin_attempt_at"] = now
        record["consecutive_alloc_failures"] = 0
        record["last_attempt_transient"] = False

    def _apply_balance_guard(
        self: ColabPoolScaler,
        queue_name: str,
        tiers: list[str],
        pool: PoolConfig | None = None,
    ) -> tuple[list[str], ScalerAction | None]:
        """Drop every tier whose CU floor the known balances cannot pay.

        A tier's floor is the strictest of the global, pool, and per-tier
        floors. With several accounts a tier is dropped only once every
        account reported and none can pay; partial readings defer to the
        driver, which checks each account on its own.
        """
        if pool is None:
            pool = self.config.pool_for_queue(queue_name)
        usage = self.state.last_usage
        if not usage:
            return tiers, None
        balance = float(usage.get("balance") or 0.0)
        multi = getattr(self.driver, "is_multi_account", False)
        balances = self._account_balances()
        known = self._known_account_balances()
        kept: list[str] = []
        dropped: list[str] = []
        floors: list[str] = []
        for tier in tiers:
            floor = self.config.effective_min_cu_balance(tier, pool)
            if floor <= 0:
                kept.append(tier)
            elif balances:
                (kept if any(value >= floor for value in balances.values()) else dropped).append(
                    tier
                )
                floors.append(f"{str(tier).upper()}={floor:.2f}")
            elif multi and known:
                kept.append(tier)
            elif balance >= floor:
                kept.append(tier)
            else:
                dropped.append(tier)
                floors.append(f"{str(tier).upper()}={floor:.2f}")
        if not kept:
            return [], ScalerAction(
                "SKIP_LOW_BALANCE",
                queue=queue_name,
                detail=(
                    f"balance {balance:.2f} CU is below the floor for "
                    f"{','.join(str(tier).upper() for tier in dropped)}"
                ),
            )
        if dropped:
            self.logger.info(
                "balance %.2f CU below the floor (%s); skipping tiers %s",
                balance,
                " ".join(floors),
                ",".join(str(tier).upper() for tier in dropped),
            )
        return kept, None

    def _lane_cooldown_remaining(self: ColabPoolScaler, lane: str, now: float) -> float:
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
