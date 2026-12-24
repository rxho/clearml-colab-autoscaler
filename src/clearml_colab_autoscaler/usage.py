"""Pool usage: combining per-account compute-unit readings.

One account failing a transient ``colab usage`` call must not make the pool
look empty. :class:`UsageMixin`, inherited by ``ColabPoolScaler``, carries a
recent cached reading for the failed account and refuses to publish a combined
figure until every enabled account is covered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .colab_cli import ColabUsage
from .redact import redact

if TYPE_CHECKING:
    from .scaler import ColabPoolScaler


class UsageMixin:
    """Combine account readings without letting a partial fetch collapse the total."""

    def _usage_cache_ttl(self: ColabPoolScaler) -> float:
        """How long a per-account reading may stand in for a failed fetch."""
        return max(3.0 * float(self.config.monitor_interval_seconds), 1800.0)

    def _expected_accounts(self: ColabPoolScaler, per_account: dict[str, ColabUsage]) -> list[str]:
        """Enabled accounts in config order; doubles without the list fall back."""
        getter = getattr(self.driver, "account_names", None)
        names = list(getter()) if callable(getter) else []
        if not names:
            names = list(per_account) + [
                name for name in self.state.account_usage if name not in per_account
            ]
        return names

    def _fetch_usage(self: ColabPoolScaler, now: float) -> ColabUsage | None:
        """Combine the pool usage, or return None when the total would be a lie.

        One account failing a transient fetch must not make the pool look
        empty: the combined figure is only published when every enabled account
        is covered by a fresh reading or a recent cached one.
        """
        self._last_account_usages = {}
        if getattr(self.driver, "is_multi_account", False) and hasattr(
            self.driver, "get_all_usage"
        ):
            per_account = self.driver.get_all_usage()
            for name, entry in per_account.items():
                self.state.account_usage[name] = {
                    "balance": float(entry.balance),
                    "usage_rate": float(entry.usage_rate),
                    "active_assignments": int(entry.active_assignments),
                    "fetched_at": now,
                }
            ttl = self._usage_cache_ttl()
            effective: dict[str, ColabUsage] = {}
            missing: list[str] = []
            for name in self._expected_accounts(per_account):
                fresh = per_account.get(name)
                if fresh is not None:
                    effective[name] = fresh
                    continue
                cached = self.state.account_usage.get(name)
                if isinstance(cached, dict) and "balance" in cached:
                    age: float | None = now - float(cached.get("fetched_at") or 0.0)
                else:
                    cached, age = None, None
                if cached is not None and age is not None and 0.0 <= age <= ttl:
                    effective[name] = ColabUsage(
                        balance=float(cached["balance"]),
                        usage_rate=float(cached.get("usage_rate") or 0.0),
                        active_assignments=int(cached.get("active_assignments") or 0),
                    )
                    self.logger.warning(
                        "using cached usage for account %s after transient fetch failure "
                        "(reading is %.0fs old)",
                        name,
                        age,
                    )
                else:
                    missing.append(name)
            # Healthy accounts keep updating their per-account series either way.
            self._last_account_usages = dict(effective)
            if missing:
                self.logger.warning(
                    "skipping combined usage total: missing usage for account(s) %s; "
                    "keeping the last known total",
                    ", ".join(missing),
                )
                return None
            if not effective:
                return None
            usage = ColabUsage(
                balance=sum(float(entry.balance) for entry in effective.values()),
                usage_rate=sum(float(entry.usage_rate) for entry in effective.values()),
                active_assignments=sum(
                    int(entry.active_assignments) for entry in effective.values()
                ),
            )
        else:
            try:
                usage = self.driver.cli.get_usage()
            except Exception as exc:
                self.logger.warning("colab usage fetch failed: %s", redact(str(exc)))
                return None
        self.state.last_usage = {
            "balance": float(usage.balance),
            "usage_rate": float(usage.usage_rate),
            "active_assignments": int(usage.active_assignments),
            "fetched_at": now,
        }
        return usage
