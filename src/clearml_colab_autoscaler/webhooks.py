"""Opt-in webhook alerting for the events that need a human.

Alerts are deduplicated per ``(event, subject)`` for
``webhook_cooldown_seconds``, delivered with the standard library only, and
never allowed to raise into the reconcile loop. The webhook URL itself is a
credential: it is registered as a secret and every message that could echo it
goes through :func:`redact`.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from .redact import redact, redact_webhook_url

logger = logging.getLogger("clearml_colab_autoscaler.webhooks")

# Only these monitor diagnostics are forwarded; the rest stay in ClearML.
_MONITOR_EVENTS = (
    "WARM_GPU_IDLE_SCHEDULING_FAULT",
    "WARM_GPU_IDLE_DEMAND_DROUGHT",
    "GPU_UNDERUTILIZED",
)
_CRITICAL = frozenset({"ORPHAN_RECOVERY_CAP_REACHED", "BALANCE_LOW"})


def severity_of(kind: str) -> str:
    return "critical" if kind in _CRITICAL else "warning"


def build_payload(
    fmt: str,
    kind: str,
    severity: str,
    summary: str,
    details: dict[str, Any] | None,
    timestamp: str,
) -> dict[str, Any]:
    """One payload per supported format; the text ones share one line."""
    line = f"[{severity}] {kind}: {summary}"
    if fmt == "slack":
        return {"text": line}
    if fmt == "discord":
        return {"content": line}
    if fmt == "feishu":
        return {"msg_type": "text", "content": {"text": line}}
    return {
        "event": kind,
        "severity": severity,
        "summary": summary,
        "details": dict(details or {}),
        "timestamp": timestamp,
    }


class WebhookAlerter:
    """Rate-limited sender for one webhook endpoint."""

    def __init__(
        self,
        url: str,
        fmt: str = "generic",
        *,
        cooldown_seconds: float = 1800.0,
        timeout: float = 10.0,
        urlopen: Callable[..., Any] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.url = url
        self.format = fmt
        self.cooldown_seconds = cooldown_seconds
        self.timeout = timeout
        self._urlopen = urlopen or urllib.request.urlopen
        self._clock = clock or time.time
        self._sent_at: dict[tuple[str, str], float] = {}

    @classmethod
    def from_config(cls, config: Any, **overrides: Any) -> WebhookAlerter:
        values: dict[str, Any] = {
            "fmt": config.webhook_format,
            "cooldown_seconds": config.webhook_cooldown_seconds,
            "timeout": config.webhook_timeout_seconds,
        }
        values.update(overrides)
        return cls(config.webhook_url, **values)

    def alert(
        self,
        kind: str,
        summary: str,
        *,
        subject: str = "pool",
        details: dict[str, Any] | None = None,
    ) -> bool:
        """Send unless the same event on the same subject is cooling down.

        Returns whether a request was attempted. Never raises.
        """
        if not self.url:
            return False
        key = (kind, subject)
        now = self._clock()
        previous = self._sent_at.get(key)
        if previous is not None and now - previous < self.cooldown_seconds:
            logger.debug("webhook %s for %s suppressed by cooldown", kind, subject)
            return False
        self._sent_at[key] = now
        severity = severity_of(kind)
        payload = build_payload(
            self.format,
            kind,
            severity,
            redact(summary),
            {
                key_: redact(value) if isinstance(value, str) else value
                for key_, value in (details or {}).items()
            },
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._urlopen(request, timeout=self.timeout) as response:
                status = getattr(response, "status", None) or response.getcode()
            if status is not None and status >= 300:
                logger.warning(
                    "webhook %s rejected %s: HTTP %s",
                    redact_webhook_url(self.url),
                    kind,
                    status,
                )
                return False
        except Exception as exc:
            logger.warning(
                "webhook %s failed for %s: %s",
                redact_webhook_url(self.url),
                kind,
                redact(str(exc)),
            )
            return False
        logger.info("webhook %s delivered %s", redact_webhook_url(self.url), kind)
        return True

    def _pool_balance(self, state: Any, accounts_total: int = 0) -> float | None:
        """The validated pool total, or None when only part of the pool reported.

        ``last_usage`` is the combined figure the scaler publishes once every
        enabled account is covered, so it is preferred. Summing the per-account
        readings is only a valid total when they are complete: on a cold start
        one account answering ``0.0`` while another fails must not look like an
        empty pool.
        """
        last = getattr(state, "last_usage", None) or {}
        if last.get("balance") is not None:
            return float(last["balance"])
        usage = dict(getattr(state, "account_usage", None) or {})
        values = [
            float(entry["balance"]) for entry in usage.values() if entry.get("balance") is not None
        ]
        if not values or (accounts_total > 0 and len(values) < accounts_total):
            return None
        return sum(values)

    def forward_tick(
        self,
        actions: list[Any],
        state: Any,
        *,
        monitor_alerts: list[dict[str, str]] | None = None,
        min_cu_balance: float = 0.0,
        accounts_total: int = 0,
    ) -> list[str]:
        """Forward what one tick produced. Returns the event kinds attempted."""
        attempted: list[str] = []
        try:
            for alert in monitor_alerts or []:
                kind = alert.get("kind", "")
                if kind not in _MONITOR_EVENTS:
                    continue
                subject = alert.get("session") or "pool"
                if self.alert(
                    kind,
                    alert.get("detail") or kind,
                    subject=subject,
                    details={"session": subject},
                ):
                    attempted.append(kind)
            balance = self._pool_balance(state, accounts_total)
            if min_cu_balance > 0 and balance is not None and balance < min_cu_balance:
                if self.alert(
                    "BALANCE_LOW",
                    f"total compute-unit balance {balance:.2f} is below min_cu_balance "
                    f"{min_cu_balance:.2f}",
                    details={"balance": balance, "min_cu_balance": min_cu_balance},
                ):
                    attempted.append("BALANCE_LOW")
            recovered = dict(getattr(state, "recovered_orphans", {}) or {})
            for action in actions:
                kind = action.kind
                if kind == "RECOVER_ORPHAN_TASK":
                    new_task = str(action.task_id or "")
                    mode = (
                        "clone"
                        if any(
                            parent != new_task and entry.get("new_task_id") == new_task
                            for parent, entry in recovered.items()
                        )
                        else "reset"
                    )
                    summary = f"{mode} recovery: {action.detail}"
                elif kind == "ORPHAN_RECOVERY_CAP_REACHED":
                    summary = action.detail
                elif kind == "SPIN_UP_FAILED":
                    summary = action.detail
                else:
                    continue
                # Deduplicate on what the event is about: a task for a
                # recovery, a queue for a failed allocation. Two recoveries on
                # one session are two different alerts.
                subject = str(action.task_id or "") if kind != "SPIN_UP_FAILED" else ""
                subject = subject or str(action.queue or action.session_name or "pool")
                if self.alert(kind, summary, subject=subject, details={"subject": subject}):
                    attempted.append(kind)
        except Exception as exc:  # never let alerting break the reconcile loop
            logger.warning("webhook forwarding failed: %s", redact(str(exc)))
        return attempted
