"""Cleanup of Colab endpoints left behind by a failed ``colab new``.

Google can finish assigning a runtime after the CLI call already failed, which
leaves an unnamed ``[?]`` endpoint that bills compute units. The driver cleans
what is visible right away and keeps a short watch for the rest. It only ever
touches an endpoint of the requested tier that appeared during the failed call.

``ColabDriver`` inherits :class:`OrphanWatchMixin`; the methods are typed against
the driver and only run on its instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .colab_cli import ColabCLI, ColabSession
from .redact import redact

if TYPE_CHECKING:
    from .driver import ColabDriver


@dataclass(frozen=True)
class _OrphanWatch:
    session_name: str
    tier: str
    before_endpoints: frozenset[str]
    expires_at: float
    account: str = "default"


class OrphanWatchMixin:
    """Cleanup of Colab endpoints left behind by a failed ``colab new``."""

    def _watch_delayed_orphan(
        self: ColabDriver,
        session_name: str,
        tier: str,
        before_endpoints: set[str],
        cleaned: list[str],
        *,
        account: str = "default",
    ) -> None:
        if cleaned or self.orphan_cleanup_delay_seconds <= 0:
            return
        watch = _OrphanWatch(
            session_name=session_name,
            tier=tier.strip().upper(),
            before_endpoints=frozenset(before_endpoints),
            expires_at=self._clock() + self.orphan_cleanup_delay_seconds,
            account=account,
        )
        with self._meta_lock:
            self._pending_orphan_watches.append(watch)

    def reap_delayed_orphans(
        self: ColabDriver,
        sessions: list[ColabSession],
        now: float,
        *,
        inflight_tiers: set[str] | None = None,
    ) -> list[str]:
        busy_tiers = {tier.strip().upper() for tier in (inflight_tiers or set()) if tier}
        with self._meta_lock:
            watches = [watch for watch in self._pending_orphan_watches if watch.expires_at >= now]
            self._pending_orphan_watches = []
        remaining: list[_OrphanWatch] = []
        cleaned: list[str] = []
        cleaned_set: set[str] = set()
        for watch in watches:
            if watch.tier in busy_tiers:
                remaining.append(watch)
                continue
            matches = [
                session
                for session in sessions
                if session.endpoint_id
                and session.endpoint_id not in watch.before_endpoints
                and session.endpoint_id not in cleaned_set
                and session.hardware.strip().upper() == watch.tier
                # Strict cross-account isolation: a watch only ever acts on
                # sessions listed by the account whose failed create raised it.
                and session.account == watch.account
                and (session.name == watch.session_name or session.name.strip() == "?")
            ]
            if not matches:
                remaining.append(watch)
                continue
            failed = False
            watch_cleaned = False
            cli = self.cli_for_account(watch.account)
            for session in matches:
                try:
                    if session.name == watch.session_name:
                        cli.stop_session(session.name)
                        self.logger.warning(
                            "ORPHAN_CLEANUP delayed stopped late-arriving named orphan %s (%s)",
                            session.name,
                            session.endpoint_id,
                        )
                    else:
                        cli.unassign_endpoint(session.endpoint_id)
                        self.logger.warning(
                            "ORPHAN_CLEANUP delayed unassigned late-arriving [?] orphan "
                            "endpoint %s tier=%s",
                            session.endpoint_id,
                            watch.tier,
                        )
                except Exception as exc:
                    failed = True
                    self.logger.warning(
                        "ORPHAN_CLEANUP delayed failed for endpoint %s: %s",
                        session.endpoint_id,
                        redact(str(exc)),
                    )
                    continue
                cleaned.append(session.endpoint_id)
                cleaned_set.add(session.endpoint_id)
                watch_cleaned = True
            if failed or not watch_cleaned:
                remaining.append(watch)
        with self._meta_lock:
            self._pending_orphan_watches = remaining + self._pending_orphan_watches
        return cleaned

    def _cleanup_post_create_orphan(
        self: ColabDriver,
        *,
        session_name: str,
        tier: str,
        before_endpoints: set[str],
        cli: ColabCLI | None = None,
        account_name: str = "default",
    ) -> list[str]:
        cli = cli or self.cli
        suffix = f" account={account_name}" if self.is_multi_account else ""
        try:
            after = cli.list_sessions()
        except Exception as exc:
            self.logger.warning("post-create orphan scan failed: %s", redact(str(exc)))
            return []
        want_tier = tier.strip().upper()
        cleaned: list[str] = []
        for session in after:
            endpoint_id = session.endpoint_id
            if not endpoint_id or endpoint_id in before_endpoints:
                continue
            if session.hardware.strip().upper() != want_tier:
                continue
            if session.name != session_name and session.name.strip() != "?":
                continue
            try:
                if session.name == session_name:
                    cli.stop_session(session_name)
                    self.logger.warning(
                        "ORPHAN_CLEANUP stopped post-create named orphan %s (%s)%s",
                        session_name,
                        endpoint_id,
                        suffix,
                    )
                else:
                    cli.unassign_endpoint(endpoint_id)
                    self.logger.warning(
                        "ORPHAN_CLEANUP unassigned post-create unnamed [?] orphan "
                        "endpoint %s tier=%s%s",
                        endpoint_id,
                        want_tier,
                        suffix,
                    )
            except Exception as exc:
                self.logger.warning(
                    "ORPHAN_CLEANUP failed for endpoint %s: %s",
                    endpoint_id,
                    redact(str(exc)),
                )
                continue
            cleaned.append(endpoint_id)
        return cleaned
