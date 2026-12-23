"""Non-blocking per-lane spin-up engine.

``ColabPoolScaler`` inherits :class:`AsyncSpinUpMixin`; the methods are typed
against the scaler and only run on its instances.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from .colab_cli import ColabTransientError
from .common import ScalerAction, _SpinUpResult
from .redact import redact

if TYPE_CHECKING:
    from .scaler import ColabPoolScaler


class AsyncSpinUpMixin:
    """Non-blocking per-lane spin-up engine."""

    def inflight_lanes(self: ColabPoolScaler) -> set[str]:
        with self._inflight_lock:
            return set(self._inflight)

    def _inflight_tiers(self: ColabPoolScaler) -> set[str]:
        return {
            tier.strip().upper()
            for lane in self.inflight_lanes()
            for tier in lane.split(",")
            if tier.strip()
        }

    def _reap_inflight_spin_ups(self: ColabPoolScaler) -> list[ScalerAction]:
        with self._inflight_lock:
            completed = list(self._completed_spin_ups)
            self._completed_spin_ups.clear()
        actions: list[ScalerAction] = []
        for res in completed:
            if res.is_transient:
                self._mark_lane_transient(res.lane, res.finished_at)
                self.logger.error("spin up aborted by transient colab error: %s", res.error or "")
                actions.append(
                    ScalerAction("SPIN_UP_ABORTED", queue=res.queue_name, detail=res.error or "")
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
        self: ColabPoolScaler, lane: str, queue_name: str, resource: dict[str, Any], detail: str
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
