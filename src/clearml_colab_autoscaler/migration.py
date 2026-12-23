"""Task-side helper for a lossless GPU-tier handoff.

A training script can stop on SIGTERM, upload one checkpoint, and let the
scaler clone the task onto a larger GPU. The original task is never reset, so
its plots and models stay attached to the parent.

The helper also registers ClearML's abort callback: the agent does not send
SIGTERM, so without it the process is killed before a large checkpoint can be
uploaded. ``_on_abort`` runs on the agent's background thread and blocks until
``upload_checkpoint`` finishes or the timeout elapses.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import threading
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger("clearml_colab_autoscaler.migration")


class MigrationHelper:
    """Three-call checkpoint bridge for a ClearML task."""

    def __init__(
        self,
        task: Any,
        artifact_name: str = "latest_checkpoint",
        r2_uri_env: str = "CHECKPOINT_R2_URI",
        abort_timeout_seconds: float = 180.0,
    ) -> None:
        if float(abort_timeout_seconds) <= 0:
            raise ValueError("abort_timeout_seconds must be > 0")
        self.task = task
        self.artifact_name = artifact_name
        self.r2_uri_env = r2_uri_env
        self.checkpoint_uri = os.environ.get(r2_uri_env) or ""
        self.abort_timeout_seconds = float(abort_timeout_seconds)
        self.generation = 0
        self._stop = False
        self._previous: dict[int, Any] = {}
        self._checkpoint_done = threading.Event()
        self._abort_registered = False

    def __enter__(self) -> MigrationHelper:
        self.install_signal_handlers()
        return self

    def __exit__(self, *_exc: object) -> Literal[False]:
        self.close()
        return False

    def install_signal_handlers(self) -> None:
        """Catch stop signals and register the ClearML abort callback."""
        for signum in (signal.SIGTERM, signal.SIGINT):
            self._previous[signum] = signal.signal(signum, self._on_signal)
        register = getattr(self.task, "register_abort_callback", None)
        if not callable(register):
            return
        try:
            register(self._on_abort, callback_execution_timeout=self.abort_timeout_seconds)
            self._abort_registered = True
        except TypeError:
            # Older ClearML builds do not know callback_execution_timeout.
            try:
                register(self._on_abort)
                self._abort_registered = True
            except (TypeError, ValueError, RuntimeError) as exc:
                logger.warning("could not register the abort callback: %s", exc)
        except (ValueError, RuntimeError) as exc:
            logger.warning("could not register the abort callback: %s", exc)

    def close(self) -> None:
        self._checkpoint_done.set()
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()
        if self._abort_registered and not self._stop:
            try:
                self.task.register_abort_callback(None)
            except Exception as exc:
                logger.warning("could not unregister the abort callback: %s", exc)
            self._abort_registered = False

    def should_stop(self) -> bool:
        return self._stop

    def load_parent_checkpoint(
        self,
        dest_path: str | Path | None = None,
    ) -> tuple[Path | None, int]:
        """Return the nearest parent checkpoint and how many generations back it is."""
        seen: set[str] = set()
        current = self.task
        for generation in range(1, 17):
            parent_id = _parent_id(current)
            if not parent_id or parent_id in seen:
                break
            seen.add(parent_id)
            parent = _load_task(parent_id)
            artifact = _artifact(parent, self.artifact_name)
            if artifact is not None:
                local = _local_copy(artifact, dest_path)
                if local:
                    self.generation = generation
                    return Path(local), generation
            current = parent
        fallback = Path(self.checkpoint_uri) if self.checkpoint_uri else None
        if fallback is not None and fallback.is_file() and fallback.stat().st_size > 0:
            return fallback, 0
        return None, 0

    def derive_seed(self, base_seed: int) -> int:
        """Stable per-generation seed. Generation 0 keeps the base seed."""
        return (int(base_seed) + self.generation * 0x9E3779B1) & 0xFFFFFFFF

    def upload_checkpoint(self, path: str | Path) -> None:
        checkpoint = Path(path)
        if not checkpoint.is_file() or checkpoint.stat().st_size <= 0:
            raise ValueError(f"checkpoint {checkpoint} is missing or empty")
        uploaded = self.task.upload_artifact(
            name=self.artifact_name,
            artifact_object=str(checkpoint),
            wait_on_upload=True,
        )
        if uploaded is False:
            raise RuntimeError("checkpoint upload did not finish")
        # Only a final upload after the abort signal may release the agent's
        # callback. Periodic mid-training uploads must not.
        if self._stop:
            self._checkpoint_done.set()

    def mark_checkpoint_done(self) -> None:
        """Wake the abort callback when the checkpoint went to external storage."""
        self._checkpoint_done.set()

    def _on_signal(self, _signum: int, _frame: object) -> None:
        self._stop = True

    def _on_abort(self, *_args: object) -> None:
        """Runs on the agent's DevWorker thread; hold it until the checkpoint lands."""
        self._stop = True
        timeout = max(1.0, self.abort_timeout_seconds - 5.0)
        self._checkpoint_done.wait(timeout=timeout)


def _parent_id(task: Any) -> str:
    parent = getattr(task, "parent", None)
    if parent is None:
        return ""
    if isinstance(parent, str):
        return parent
    return str(getattr(parent, "id", "") or "")


def _load_task(task_id: str) -> Any:
    from clearml import Task

    return Task.get_task(task_id=task_id)


def _artifact(task: Any, name: str) -> Any:
    artifacts = getattr(task, "artifacts", None) or {}
    if isinstance(artifacts, dict):
        return artifacts.get(name)
    return getattr(artifacts, name, None)


def _local_copy(artifact: Any, dest_path: str | Path | None) -> str | None:
    try:
        local = artifact.get_local_copy(extract_archive=False, raise_on_error=True)
    except TypeError:
        local = artifact.get_local_copy()
    if not local:
        return None
    if dest_path is None:
        return str(local)
    destination = Path(dest_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local, destination)
    return str(destination)
