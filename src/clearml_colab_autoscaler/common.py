"""Small shared pieces used by the scaler and its extracted mixins."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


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
