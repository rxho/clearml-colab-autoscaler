"""Background queue-overlap dataset prefetcher daemon.

Watches the ClearML queues a worker listens to, reads the ``datasets``
configuration object of pending tasks, and hydrates them into the local
dataset cache while the current job is still running — so the next task
starts training at 100% GPU instead of downloading at 0%.

Every step is best-effort: transient API, network, or download failures are
logged with redacted URLs and never crash the daemon loop.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal as _signal
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .cli import configure_logging
from .dataset_cache import (
    DatasetCache,
    DatasetSpec,
    DatasetValidationError,
    parse_dataset_specs,
    parse_local_map_env,
    parse_search_dirs_env,
)

logger = logging.getLogger("clearml_colab_autoscaler.prefetch")


@dataclass
class PrefetchTickSummary:
    """What one ``tick`` observed and did."""

    pending_tasks: int = 0
    datasets_seen: int = 0
    downloaded: int = 0
    cache_hits: int = 0
    skipped_low_disk: int = 0
    would_download: int = 0
    errors: int = 0


def _unwrap_list(response: Any, field: str) -> list[Any]:
    if response is None:
        return []
    if isinstance(response, dict):
        return list(response.get(field) or [])
    wrapped = getattr(response, field, None)
    if wrapped is not None:
        return list(wrapped)
    if isinstance(response, (str, bytes)):
        return []
    try:
        return list(response)
    except TypeError:
        return []


def _attribute_or_key(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _configuration_value(task: Any, config_name: str) -> Any:
    configuration = getattr(task, "configuration", None)
    if configuration is None:
        return None
    item = None
    if isinstance(configuration, Mapping):
        item = configuration.get(config_name)
    else:
        for entry in configuration:
            if _attribute_or_key(entry, "name") == config_name:
                item = entry
                break
    if item is None:
        return None
    if isinstance(item, Mapping):
        return item.get("value")
    value = getattr(item, "value", None)
    if value is not None:
        return value
    return item if isinstance(item, str) else None


def _task_specs(task: Any, config_name: str) -> list[DatasetSpec]:
    raw = _configuration_value(task, config_name)
    if not raw:
        return []
    try:
        return list(parse_dataset_specs(raw).values())
    except (DatasetValidationError, ValueError) as exc:
        logger.warning(
            "ignoring malformed datasets config on task %s: %s",
            getattr(task, "id", "?"),
            exc,
        )
        return []


class DataPrefetcher:
    """Hydrate datasets of upcoming queue tasks while the current one runs."""

    def __init__(
        self,
        api_client: Any,
        cache: DatasetCache,
        queues: list[str],
        *,
        worker_id: str = "",
        lookahead: int = 3,
        config_name: str = "datasets",
        dry_run: bool = False,
    ) -> None:
        self.api_client = api_client
        self.cache = cache
        self.queues = list(queues)
        self.worker_id = worker_id
        self.lookahead = max(1, int(lookahead))
        self.config_name = config_name
        self.dry_run = bool(dry_run)

    def tick(self) -> PrefetchTickSummary:
        summary = PrefetchTickSummary()
        protected = self._protected_keys()
        pending = self._pending_task_ids()
        summary.pending_tasks = len(pending)
        if not pending:
            return summary
        try:
            response = self.api_client.tasks.get_all(
                id=pending,
                only_fields=["id", "name", "configuration"],
            )
            tasks = _unwrap_list(response, "tasks")
        except Exception as exc:
            logger.warning("prefetch task lookup failed: %s", exc)
            summary.errors += 1
            return summary
        requested: set[str] = set()
        for task in tasks:
            for spec in _task_specs(task, self.config_name):
                if spec.key in requested:
                    continue
                requested.add(spec.key)
                summary.datasets_seen += 1
                self._hydrate(spec, protected, summary)
        return summary

    def _hydrate(
        self,
        spec: DatasetSpec,
        protected: set[str],
        summary: PrefetchTickSummary,
    ) -> None:
        try:
            result = self.cache.hydrate(
                spec,
                mode="prefetch",
                pin=False,
                protected_keys=protected,
                dry_run=self.dry_run,
            )
        except Exception as exc:
            logger.warning("prefetch hydrate failed for %s: %s", spec.key, exc)
            summary.errors += 1
            return
        if result.source == "downloaded":
            summary.downloaded += 1
        elif result.source == "cache_hit":
            summary.cache_hits += 1
        elif result.source == "skipped_low_disk":
            summary.skipped_low_disk += 1
        elif result.source == "would_download":
            summary.would_download += 1

    def _pending_task_ids(self) -> list[str]:
        try:
            listed = _unwrap_list(self.api_client.queues.get_all(), "queues")
        except Exception as exc:
            logger.warning("prefetch queue listing failed: %s", exc)
            return []
        pending: list[str] = []
        seen: set[str] = set()
        for name in self.queues:
            queue = next(
                (item for item in listed if str(_attribute_or_key(item, "name") or "") == name),
                None,
            )
            if queue is None:
                continue
            for entry in _unwrap_list(_attribute_or_key(queue, "entries"), "entries") or []:
                task_id = _attribute_or_key(entry, "task")
                if task_id and str(task_id) not in seen:
                    seen.add(str(task_id))
                    pending.append(str(task_id))
                if len(pending) >= self.lookahead:
                    return pending
        return pending

    def _protected_keys(self) -> set[str]:
        """Datasets the currently running task needs; LRU must never evict them."""
        if not self.worker_id:
            return set()
        try:
            workers = _unwrap_list(self.api_client.workers.get_all(), "workers")
        except Exception as exc:
            logger.warning("prefetch worker listing failed: %s", exc)
            return set()
        task_id = ""
        for worker in workers:
            if str(_attribute_or_key(worker, "id") or "") != self.worker_id:
                continue
            task = _attribute_or_key(worker, "task")
            task_id = str(_attribute_or_key(task, "id") or task or "")
            break
        if not task_id:
            return set()
        try:
            response = self.api_client.tasks.get_all(
                id=[task_id],
                only_fields=["id", "configuration"],
            )
            tasks = _unwrap_list(response, "tasks")
        except Exception as exc:
            logger.warning("prefetch running-task lookup failed: %s", exc)
            return set()
        keys: set[str] = set()
        for task in tasks:
            for spec in _task_specs(task, self.config_name):
                keys.add(spec.key)
        return keys


def build_api_client(config_file: str | None) -> Any:
    if config_file:
        os.environ["CLEARML_CONFIG_FILE"] = config_file
    from clearml.backend_api.session.client import APIClient

    return APIClient()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="clearml-colab-prefetch",
        description="Prefetch ClearML task datasets into the local cache.",
    )
    parser.add_argument("--config-file", default="", help="ClearML conf for APIClient")
    parser.add_argument("--queues", nargs="+", default=[], help="queues in priority order")
    parser.add_argument("--worker-id", default="", help="this worker's ClearML worker id")
    parser.add_argument("--cache-root", default="", help="overrides CLEARML_DATA_CACHE_ROOT")
    parser.add_argument("--mount-root", default="", help="overrides CLEARML_DATA_MOUNT_ROOT")
    parser.add_argument("--min-free-gb", type=float, default=None, help="overrides env")
    parser.add_argument("--min-free-pct", type=float, default=None, help="overrides env")
    parser.add_argument("--max-cache-gb", type=float, default=0.0)
    parser.add_argument("--connections", type=int, default=None, help="overrides env")
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--lookahead", type=int, default=3)
    parser.add_argument("--local-map", action="append", default=[], help="key=/path")
    parser.add_argument("--local-search-dir", action="append", default=[])
    parser.add_argument("--no-aria2", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    configure_logging()
    # Environment first (injected by the VM bootstrap), CLI flags override.
    env = os.environ
    default_cache_root = "/content/clearml_data_cache"
    cache_root = args.cache_root or env.get("CLEARML_DATA_CACHE_ROOT") or default_cache_root
    mount_root = args.mount_root or env.get("CLEARML_DATA_MOUNT_ROOT") or "/data"
    min_free_gb = float(
        args.min_free_gb
        if args.min_free_gb is not None
        else (env.get("CLEARML_DATA_MIN_FREE_GB") or 25.0)
    )
    min_free_pct = float(
        args.min_free_pct
        if args.min_free_pct is not None
        else (env.get("CLEARML_DATA_MIN_FREE_PCT") or 15.0)
    )
    connections = int(
        args.connections
        if args.connections is not None
        else (env.get("CLEARML_DATA_CONNECTIONS") or 16)
    )
    local_map: dict[str, Any] = dict(parse_local_map_env(env.get("CLEARML_DATA_LOCAL_MAP")))
    for entry in args.local_map:
        key, separator, value = entry.partition("=")
        if separator and key.strip() and value.strip():
            local_map[key.strip()] = value.strip()
    search_dirs = [str(path) for path in parse_search_dirs_env(env.get("CLEARML_DATA_SEARCH_DIRS"))]
    search_dirs.extend(path for path in args.local_search_dir if path.strip())

    stop = threading.Event()
    previous: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: object) -> None:
        stop.set()

    for signum in (_signal.SIGINT, _signal.SIGTERM):
        previous[signum] = _signal.signal(signum, _on_signal)
    try:
        api_client = build_api_client(args.config_file or None)
        cache = DatasetCache(
            cache_root,
            mount_root,
            local_map=local_map,
            local_search_dirs=search_dirs,
            min_free_gb=min_free_gb,
            min_free_pct=min_free_pct,
            max_cache_gb=args.max_cache_gb,
            connections=connections,
            use_aria2=not args.no_aria2,
        )
        prefetcher = DataPrefetcher(
            api_client,
            cache,
            args.queues,
            worker_id=args.worker_id,
            lookahead=args.lookahead,
            dry_run=args.dry_run,
        )
        while True:
            summary = prefetcher.tick()
            logger.info(
                "prefetch tick pending=%s datasets=%s downloaded=%s cache_hits=%s "
                "skipped_low_disk=%s would_download=%s errors=%s",
                summary.pending_tasks,
                summary.datasets_seen,
                summary.downloaded,
                summary.cache_hits,
                summary.skipped_low_disk,
                summary.would_download,
                summary.errors,
            )
            if args.once or stop.wait(max(0.0, args.poll_interval)):
                return 0
    finally:
        for installed_signum, previous_handler in previous.items():
            _signal.signal(installed_signum, previous_handler)
