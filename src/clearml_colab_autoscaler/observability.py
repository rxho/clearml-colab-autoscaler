"""Opt-in ``/healthz`` and Prometheus ``/metrics`` endpoints.

Built on ``http.server`` from the standard library, so the scaler gains a
cloud-native probe surface without a new runtime dependency.

* :class:`MetricsStore` is the thread-safe half: one snapshot per tick plus
  cumulative counters. It can be used without the HTTP server, for example in
  tests or to expose the numbers somewhere else.
* :class:`ObservabilityServer` adds a daemon-thread HTTP server that renders
  the store.

The endpoints only ever expose pool numbers. Credentials, tokens, and webhook
URLs never enter the store.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from . import __version__
from .common import _get, _task_id
from .redact import redact

logger = logging.getLogger("clearml_colab_autoscaler.observability")

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
UNKNOWN = "unknown"


def escape_label(value: str) -> str:
    """Escape a label value per the Prometheus text exposition format."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def format_value(value: float | int | None) -> str:
    if value is None:
        return "NaN"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return repr(float(value))


def family(
    name: str,
    help_text: str,
    samples: Iterable[tuple[Iterable[tuple[str, object]] | None, float | int | None]],
) -> str:
    """Render one gauge family. A sample's labels are (name, value) pairs."""
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
    for labels, value in samples:
        pairs = list(labels or [])
        if pairs:
            rendered = ",".join(f'{key}="{escape_label(str(item))}"' for key, item in pairs)
            lines.append(f"{name}{{{rendered}}} {format_value(value)}")
        elif value is not None:
            lines.append(f"{name} {format_value(value)}")
    return "\n".join(lines)


def counter_family(
    name: str, help_text: str, counter: Mapping[tuple[str, ...], float], keys: list[str]
) -> str:
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} counter"]
    for values, count in sorted(counter.items()):
        labels = ",".join(
            f'{key}="{escape_label(item)}"' for key, item in zip(keys, values, strict=True)
        )
        lines.append(f"{name}{{{labels}}} {count}")
    return "\n".join(lines)


@dataclass
class TickSnapshot:
    """What one finished tick observed. Replaced wholesale, never mutated."""

    last_tick_at: float | None = None
    last_tick_duration_seconds: float | None = None
    clearml_ok: bool | None = None
    colab_ok: bool = True
    accounts_total: int = 0
    balance: dict[str, float] = field(default_factory=dict)
    usage_rate: dict[str, float] = field(default_factory=dict)
    idle_burn_cu_hr: float | None = None
    sessions: list[dict[str, str]] = field(default_factory=list)
    workers: list[dict[str, str]] = field(default_factory=list)
    queue_backlog: dict[str, int] = field(default_factory=dict)
    gpu_metrics: list[dict[str, Any]] = field(default_factory=list)


def _covers_pool(series: Mapping[str, float], accounts_total: int) -> bool:
    """Whether one series accounts for every configured account."""
    return accounts_total <= 0 or len(series) >= accounts_total


def snapshot_from_pool(
    *,
    state: Any,
    sessions: Iterable[Any],
    managed: list[Any],
    external: list[Any],
    queues: dict[str, Any],
    accounts_total: int,
    session_prefix: str = "",
) -> TickSnapshot:
    """Read the pool shape from what a tick already fetched."""
    usage = dict(getattr(state, "account_usage", None) or {})
    if not usage:
        last = getattr(state, "last_usage", None) or {}
        if last:
            usage = {"default": last}
    snapshot = TickSnapshot(
        accounts_total=accounts_total or len(usage),
        balance={
            name: float(entry["balance"]) for name, entry in usage.items() if "balance" in entry
        },
        usage_rate={
            name: float(entry["usage_rate"])
            for name, entry in usage.items()
            if "usage_rate" in entry
        },
    )
    telemetry = getattr(state, "telemetry", None) or {}
    burn = telemetry.get("idle_burn_cu_hr")
    if burn is not None:
        snapshot.idle_burn_cu_hr = float(burn)
    known = set(getattr(state, "sessions", {}) or {})
    for session in sessions:
        name = str(_get(session, "name") or "")
        # ``?`` is an unnamed endpoint and never managed.
        managed_session = name in known or (session_prefix and name.startswith(session_prefix))
        snapshot.sessions.append(
            {
                "account": str(_get(session, "account") or UNKNOWN),
                "tier": str(_get(session, "hardware") or UNKNOWN).upper(),
                "managed": "true" if managed_session else "false",
            }
        )
    for kind, group in (("managed", managed), ("external", external)):
        for worker in group:
            snapshot.workers.append(
                {"kind": kind, "state": "busy" if _task_id(worker) is not None else "idle"}
            )
    for name, queue in queues.items():
        entries = _get(queue, "entries")
        snapshot.queue_backlog[str(name)] = len(list(entries or []))
    for row in (telemetry.get("workers") or {}).values():
        snapshot.gpu_metrics.append(
            {
                "worker": str(row.get("name") or ""),
                "tier": str(row.get("tier") or UNKNOWN).upper(),
                "gpu_utilization": row.get("gpu_utilization"),
                "power_tdp_pct": row.get("power_tdp_pct"),
            }
        )
    return snapshot


class MetricsStore:
    """Thread-safe snapshot plus cumulative, monotonic counters."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._snapshot = TickSnapshot()
        self._started_at = self._clock()
        self.spin_up_total: Counter[tuple[str, ...]] = Counter()
        self.orphan_recoveries_total: Counter[tuple[str, ...]] = Counter()

    def record(
        self,
        snapshot: TickSnapshot | None = None,
        *,
        spin_ups: Iterable[tuple[str, ...]] = (),
        recoveries: Iterable[str] = (),
        now: float | None = None,
        colab_ok: bool | None = None,
        clearml_ok: bool | None = None,
    ) -> None:
        """Replace the snapshot when one is given and bump the counters.

        Without a snapshot the last numbers stay and only the health flags
        change, which is what an aborted tick should report.
        """
        with self._lock:
            if snapshot is not None:
                snapshot.last_tick_at = self._clock() if now is None else now
                self._snapshot = snapshot
            elif colab_ok is not None or clearml_ok is not None:
                self._snapshot = replace(
                    self._snapshot,
                    colab_ok=self._snapshot.colab_ok if colab_ok is None else colab_ok,
                    clearml_ok=(self._snapshot.clearml_ok if clearml_ok is None else clearml_ok),
                )
            self.spin_up_total.update(spin_ups)
            self.orphan_recoveries_total.update((mode,) for mode in recoveries)

    def health(self, stale_seconds: float, now: float | None = None) -> tuple[int, dict[str, Any]]:
        current = self._clock() if now is None else now
        with self._lock:
            snapshot = self._snapshot
            started_at = self._started_at
        age = None if snapshot.last_tick_at is None else max(0.0, current - snapshot.last_tick_at)
        starting_up = snapshot.last_tick_at is None and current - started_at <= stale_seconds
        fresh = age is not None and age <= stale_seconds
        healthy = starting_up or (snapshot.clearml_ok is True and fresh)
        body = {
            "status": "ok" if healthy else "degraded",
            "version": __version__,
            "last_tick_age_seconds": round(age, 3) if age is not None else None,
            "clearml_ok": snapshot.clearml_ok,
            "colab_ok": snapshot.colab_ok,
            "accounts_total": snapshot.accounts_total,
            "accounts_healthy": len(snapshot.balance),
        }
        return (200 if healthy else 503), body

    def render(self, stale_seconds: float = 120.0) -> str:
        with self._lock:
            snapshot = self._snapshot
            spin_ups: Counter[tuple[str, ...]] = Counter(self.spin_up_total)
            recoveries: Counter[tuple[str, ...]] = Counter(self.orphan_recoveries_total)
        active: Counter[tuple[str, str, str]] = Counter()
        for session in snapshot.sessions:
            active[(session["account"], session["tier"], session["managed"])] += 1
        workers: Counter[tuple[str, str]] = Counter()
        for worker in snapshot.workers:
            workers[(worker["kind"], worker["state"])] += 1
        # A partial set of accounts is not a total: while one account's fetch
        # fails on a cold start, only the per-account series are published.
        total_families: list[str] = []
        if snapshot.balance and _covers_pool(snapshot.balance, snapshot.accounts_total):
            total_families.append(
                family(
                    "clearml_colab_balance_total_cu",
                    "Compute-unit balance summed over every Colab account.",
                    [({}, sum(snapshot.balance.values()))],
                )
            )
        if snapshot.usage_rate and _covers_pool(snapshot.usage_rate, snapshot.accounts_total):
            total_families.append(
                family(
                    "clearml_colab_usage_rate_total_cu_hr",
                    "Compute-unit burn per hour summed over every Colab account.",
                    [({}, sum(snapshot.usage_rate.values()))],
                )
            )
        blocks = [
            family(
                "clearml_colab_balance_cu",
                "Compute-unit balance per Colab account.",
                [([("account", name)], value) for name, value in snapshot.balance.items()],
            ),
            *total_families,
            family(
                "clearml_colab_usage_rate_cu_hr",
                "Compute-unit burn per hour per Colab account.",
                [([("account", name)], value) for name, value in snapshot.usage_rate.items()],
            ),
            family(
                "clearml_colab_idle_burn_cu_hr",
                "Compute units per hour spent on managed workers with no task.",
                [({}, snapshot.idle_burn_cu_hr)] if snapshot.idle_burn_cu_hr is not None else [],
            ),
            family(
                "clearml_colab_active_sessions",
                "Colab sessions by account, tier, and whether the scaler manages them.",
                [
                    (
                        [("account", a), ("tier", t), ("managed", m)],
                        count,
                    )
                    for (a, t, m), count in active.items()
                ],
            ),
            family(
                "clearml_colab_workers",
                "Online ClearML workers by kind and state.",
                [([("kind", k), ("state", s)], n) for (k, s), n in workers.items()],
            ),
            family(
                "clearml_colab_queue_backlog",
                "Tasks waiting in each watched ClearML queue.",
                [([("queue", name)], count) for name, count in snapshot.queue_backlog.items()],
            ),
            counter_family(
                "clearml_colab_spin_up_total",
                "Runtime allocations by account, tier lane, and result.",
                spin_ups,
                ["account", "tier", "result"],
            ),
            counter_family(
                "clearml_colab_orphan_recoveries_total",
                "Recovered orphan tasks by mode; capped means recovery was refused.",
                recoveries,
                ["mode"],
            ),
            family(
                "clearml_colab_worker_gpu_utilization_pct",
                "GPU utilization reported by the task on each worker.",
                [
                    ([("worker", m["worker"]), ("tier", m["tier"])], m["gpu_utilization"])
                    for m in snapshot.gpu_metrics
                    if m["gpu_utilization"] is not None
                ],
            ),
            family(
                "clearml_colab_worker_gpu_power_tdp_pct",
                "GPU power draw as a percentage of thermal design power.",
                [
                    ([("worker", m["worker"]), ("tier", m["tier"])], m["power_tdp_pct"])
                    for m in snapshot.gpu_metrics
                    if m["power_tdp_pct"] is not None
                ],
            ),
            family(
                "clearml_colab_tick_duration_seconds",
                "Duration of the last reconcile tick.",
                [({}, snapshot.last_tick_duration_seconds)]
                if snapshot.last_tick_duration_seconds is not None
                else [],
            ),
            family(
                "clearml_colab_last_tick_timestamp_seconds",
                "Unix time of the last completed reconcile tick.",
                [({}, snapshot.last_tick_at)] if snapshot.last_tick_at is not None else [],
            ),
        ]
        return "\n\n".join(blocks) + "\n"


def _not_found(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(404)
    handler.send_header("Content-Type", "text/plain; charset=utf-8")
    handler.end_headers()
    handler.wfile.write(b"not found\n")


class _Handler(BaseHTTPRequestHandler):
    server_version = "clearml-colab-autoscaler"
    sys_version = ""

    def do_GET(self) -> None:
        server = self.server
        assert isinstance(server, ObservabilityServer)
        path = urlsplit(self.path).path
        if path == "/healthz":
            code, body = server.store.health(server.stale_seconds)
            payload = json.dumps(body).encode("utf-8")
            content_type = "application/json"
        elif path == "/metrics":
            payload = server.store.render(server.stale_seconds).encode("utf-8")
            code, content_type = 200, CONTENT_TYPE
        else:
            _not_found(self)
            return
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        # Probe traffic is constant; logging it would be noise.
        logger.debug("observability %s", redact(format % args))


class ObservabilityServer(ThreadingHTTPServer):
    """Serves ``/healthz`` and ``/metrics`` from a :class:`MetricsStore`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: str,
        port: int,
        store: MetricsStore | None = None,
        *,
        stale_seconds: float = 120.0,
    ) -> None:
        self.store = store or MetricsStore()
        self.stale_seconds = stale_seconds
        self._thread: threading.Thread | None = None
        super().__init__((address, port), _Handler)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def start(self) -> None:
        """Serve on a daemon thread. Binding already happened in the constructor."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self.serve_forever, name="observability", daemon=True
        )
        self._thread.start()
        logger.info("observability endpoints on %s:%s", self.server_address[0], self.port)

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            self.shutdown()
            thread.join(timeout=5)
        self.server_close()
