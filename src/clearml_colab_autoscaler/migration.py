"""Task-side helper for a lossless GPU-tier handoff.

A training script can stop on SIGTERM, upload one checkpoint, and let the
scaler clone the task onto a larger GPU. The original task is never reset, so
its plots and models stay attached to the parent.
"""

from __future__ import annotations

import os
import shutil
import signal
from pathlib import Path
from typing import Any


class MigrationHelper:
    """Three-call checkpoint bridge for a ClearML task."""

    def __init__(
        self,
        task: Any,
        artifact_name: str = "latest_checkpoint",
        r2_uri_env: str = "CHECKPOINT_R2_URI",
    ) -> None:
        self.task = task
        self.artifact_name = artifact_name
        self.r2_uri_env = r2_uri_env
        self.checkpoint_uri = os.environ.get(r2_uri_env) or ""
        self.generation = 0
        self._stop = False
        self._previous: dict[int, Any] = {}

    def __enter__(self) -> MigrationHelper:
        self.install_signal_handlers()
        return self

    def __exit__(self, *_exc: object) -> bool:
        self.close()
        return False

    def install_signal_handlers(self) -> None:
        """Catch stop signals without exiting the process."""
        for signum in (signal.SIGTERM, signal.SIGINT):
            self._previous[signum] = signal.signal(signum, self._on_signal)

    def close(self) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()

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

    def _on_signal(self, _signum: int, _frame: object) -> None:
        self._stop = True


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
