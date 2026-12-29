"""Official ClearML ``CloudDriver`` for Colab GPU runtimes.

Safety invariants enforced here:

* Session names are colon-free so they fit ClearML's ``WorkerId`` regex.
* ``colab new`` is never wrapped in a short timeout, and assign retries are 0.
* Per-tier, per-GPU, and per-TPU caps count every active session on the
  account, including unmanaged ones, before an allocation is attempted.
* ``spin_down_worker`` refuses any id that does not start with ``session_prefix``.
* A bootstrap failure immediately stops the VM it just allocated.
* Colab VMs receive worker-facing public ClearML URLs, not the scaler's LAN hosts.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import attr
from clearml.automation.auto_scaler import WorkerId
from clearml.automation.cloud_driver import CloudDriver

# Re-exported for backward compatibility: these used to live in this module.
from .bootstrap import _daemon_launch as _daemon_launch
from .bootstrap import _prefetch_daemon_launch as _prefetch_daemon_launch
from .bootstrap import render_bootstrap_script as render_bootstrap_script
from .bootstrap import render_clearml_conf as render_clearml_conf
from .colab_cli import (
    DEFAULT_CREATE_REQUEST_TIMEOUT,
    ColabAllocationError,
    ColabCLI,
    ColabSession,
    ColabTransientError,
    ColabUsage,
    is_tpu_tier,
)
from .config import ColabAccountConfig
from .keepalive import KeepaliveManager
from .orphan_watch import OrphanWatchMixin
from .orphan_watch import _OrphanWatch as _OrphanWatch
from .redact import redact, register_secrets

logger = logging.getLogger("clearml_colab_autoscaler.driver")


_ALLOCATION_MARKERS = (
    "503",
    "502",
    "504",
    "412",
    "429",
    "TooManyAssignmentsError",
    "Allocation refused",
    "QUOTA_DENIED",
    "DENYLISTED",
    "UNAVAILABLE",
    "ReadTimeout",
)
_UNSAFE_ID = re.compile(r"[\s\x00-\x1f'\"\\;|&$`<>]")


def _is_allocation_failure(exc: BaseException) -> bool:
    if isinstance(exc, ColabAllocationError):
        return True
    text = str(exc)
    return any(marker in text for marker in _ALLOCATION_MARKERS)


def _count_tpu(sessions: list[ColabSession]) -> int:
    return sum(1 for session in sessions if session.is_tpu)


@dataclass(frozen=True)
class _AccountSlot:
    name: str
    cli: ColabCLI
    # Per-tier caps already merged with the global `colab.tier_limits`.
    tier_limits: dict[str, int]
    # None means no cap on this account's GPU or TPU sessions.
    max_gpu: int | None
    max_tpu: int | None
    priority: int


@dataclass
class _AccountSnapshot:
    healthy: list[_AccountSlot] = field(default_factory=list)
    before_endpoints: dict[str, set[str]] = field(default_factory=dict)
    active_by_tier: dict[str, Counter[str]] = field(default_factory=dict)
    active_gpu: dict[str, int] = field(default_factory=dict)
    active_tpu: dict[str, int] = field(default_factory=dict)
    active_managed: dict[str, int] = field(default_factory=dict)
    existing: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _AllocationPolicy:
    resource: dict
    account_balances: dict[str, float]
    min_cu_balance: float
    tier_floors: dict[str, float]
    resource_limits: dict[str, int]
    selection_policy: str
    high_mem_tiers: set[str]


@dataclass(frozen=True)
class _AllocationAttempt:
    session_name: str | None = None
    failure: str = ""
    error: Exception | None = None


@dataclass
class _AllocationFailures:
    last_transient: Exception | None = None
    non_transient: bool = False


@attr.s
class ColabDriver(OrphanWatchMixin, CloudDriver):
    """ClearML cloud driver that allocates Colab GPU sessions."""

    worker_api_server = attr.ib(default="")
    worker_web_server = attr.ib(default="")
    worker_files_server = attr.ib(default="")
    colab_bin = attr.ib(default="colab")
    auth_mode = attr.ib(default="adc")
    session_prefix = attr.ib(default="cml-colab-")
    workers_prefix = attr.ib(default="cml-colab")
    resource_name = attr.ib(default="gpu")
    tpu_resource_name = attr.ib(default="tpu")
    tier_limits = attr.ib(factory=dict, type=dict[str, int])
    high_mem_tiers = attr.ib(factory=list, type=list[str])
    max_account_gpu = attr.ib(default=None)
    max_account_tpu = attr.ib(default=1)
    min_cu_balance = attr.ib(default=0.0)
    tier_min_cu_balance = attr.ib(factory=dict, type=dict[str, float])
    create_request_timeout_seconds = attr.ib(default=DEFAULT_CREATE_REQUEST_TIMEOUT)
    orphan_cleanup_delay_seconds = attr.ib(default=60.0)
    clock = attr.ib(default=None)
    accounts = attr.ib(factory=list, type=list[Any])
    account_selection_policy = attr.ib(default="highest_balance")
    account_tier_cooldown_seconds = attr.ib(default=120.0)
    cli = attr.ib(default=None)
    keepalive_manager = attr.ib(default=None)
    bootstrap_exec_timeout = attr.ib(default=300.0)
    bootstrap_os_timeout = attr.ib(default=360.0)
    keepalive_tick_seconds = attr.ib(default=20.0)
    keepalive_rotate_seconds = attr.ib(default=90.0)
    keepalive_exec_timeout_seconds = attr.ib(default=140.0)
    keepalive_os_timeout_seconds = attr.ib(default=175.0)
    enable_data_prefetch = attr.ib(default=False)
    data_cache_root = attr.ib(default="/content/clearml_data_cache")
    data_mount_root = attr.ib(default="/data")
    data_min_free_gb = attr.ib(default=25.0)
    data_min_free_pct = attr.ib(default=15.0)
    data_max_cache_gb = attr.ib(default=0.0)
    data_download_connections = attr.ib(default=16)
    data_prefetch_poll_interval_seconds = attr.ib(default=15.0)
    data_prefetch_lookahead = attr.ib(default=3)
    data_prefetch_package_spec = attr.ib(
        default="git+https://github.com/rxho/clearml-colab-autoscaler.git"
    )
    data_install_aria2 = attr.ib(default=True)
    data_local_map = attr.ib(factory=dict, type=dict[str, str])
    data_local_search_dirs = attr.ib(factory=list, type=list[str])

    def _data_env(self) -> dict[str, str]:
        """Cache settings inherited by tasks calling ``ensure_datasets()``."""
        env = {
            "CLEARML_DATA_CACHE_ROOT": str(self.data_cache_root),
            "CLEARML_DATA_MOUNT_ROOT": str(self.data_mount_root),
        }
        if self.data_local_map:
            env["CLEARML_DATA_LOCAL_MAP"] = json.dumps(
                {str(key): str(path) for key, path in dict(self.data_local_map).items()},
                sort_keys=True,
            )
        if self.data_local_search_dirs:
            env["CLEARML_DATA_SEARCH_DIRS"] = os.pathsep.join(
                str(path) for path in self.data_local_search_dirs
            )
        return env

    def __attrs_post_init__(self) -> None:
        # Do not call CloudDriver.__attrs_post_init__: that constructs a ClearML
        # Session from the scaler host's conf and would bake LAN endpoints into
        # later helpers. Colab VMs get an explicit worker-facing conf instead.
        self.scaler = None
        self.last_metadata: dict[str, Any] | None = None
        self._meta_lock = threading.Lock()
        self._metadata_by_session: dict[str, dict[str, Any]] = {}
        self._pending_orphan_watches: list[_OrphanWatch] = []
        self._clock = self.clock or time.time
        self._session_accounts: dict[str, str] = {}
        self._account_tier_cooldown: dict[tuple[str, str], float] = {}
        self._rr_cursor = 0
        self.last_stop_verified = False
        register_secrets(self.secret_key, self.git_pass, self.auth_token)
        self._explicit_accounts = bool(self.accounts)
        self._accounts: dict[str, _AccountSlot] = {}
        for index, account in enumerate(self.accounts):
            if not isinstance(account, ColabAccountConfig | _AccountSlot):
                raise TypeError(f"unsupported Colab account entry: {account!r}")
            if isinstance(account, _AccountSlot):
                slot = account
            else:
                slot = _AccountSlot(
                    name=account.name,
                    cli=ColabCLI(
                        colab_bin=self.colab_bin,
                        auth_mode=account.auth_mode or self.auth_mode,
                        create_request_timeout=self.create_request_timeout_seconds,
                        account_name=account.name,
                        credentials_file=account.credentials_file or None,
                        config_path=account.config_path or None,
                    ),
                    tier_limits=dict(getattr(account, "tier_limits", {}) or {}),
                    max_gpu=(
                        self.max_account_gpu if account.max_gpu is None else int(account.max_gpu)
                    ),
                    max_tpu=(
                        self.max_account_tpu if account.max_tpu is None else int(account.max_tpu)
                    ),
                    priority=int(account.priority),
                )
            self._accounts[slot.name] = slot
            if index == 0 and self.cli is None:
                self.cli = slot.cli
        if not self._accounts:
            if self.cli is None:
                self.cli = ColabCLI(
                    colab_bin=self.colab_bin,
                    auth_mode=self.auth_mode,
                    create_request_timeout=self.create_request_timeout_seconds,
                )
            self._accounts = {
                "default": _AccountSlot(
                    "default",
                    self.cli,
                    {str(key).upper(): value for key, value in self.tier_limits.items()},
                    self.max_account_gpu,
                    self.max_account_tpu,
                    0,
                )
            }
        if self.keepalive_manager is None:
            self.keepalive_manager = KeepaliveManager(
                self.cli,
                cli_resolver=self.cli_for_session,
                sessions_provider=self.list_all_sessions,
                session_prefix=self.session_prefix,
                tick_sec=self.keepalive_tick_seconds,
                rotate_sec=self.keepalive_rotate_seconds,
                exec_timeout=self.keepalive_exec_timeout_seconds,
                os_timeout=self.keepalive_os_timeout_seconds,
            )

    def kind(self) -> str:
        return "Colab"

    def instance_type_key(self) -> str:
        return "gpu_tier"

    def instance_id_command(self) -> str:
        return 'echo "${COLAB_SESSION_NAME:-unknown}"'

    @property
    def logger(self) -> logging.Logger:
        scaler = getattr(self, "scaler", None)
        scaler_logger = getattr(scaler, "logger", None) if scaler is not None else None
        if scaler_logger is not None:
            return scaler_logger
        return logger

    # -- multi-account plumbing -------------------------------------------

    def _slots(self) -> list[_AccountSlot]:
        slots = list(self._accounts.values())
        if not self._explicit_accounts:
            # Legacy single-account drivers keep working when tests or callers
            # swap ``driver.cli`` after construction.
            slots = [replace(slot, cli=self.cli) for slot in slots]
        return slots

    @property
    def is_multi_account(self) -> bool:
        return len(self._accounts) > 1

    def account_names(self) -> list[str]:
        return list(self._accounts)

    def cli_for_account(self, account_name: str) -> ColabCLI:
        for slot in self._slots():
            if slot.name == account_name:
                return slot.cli
        return self.cli

    def cli_for_session(self, session_name: str) -> ColabCLI:
        return self.cli_for_account(self.account_for_session(session_name))

    def account_for_session(self, session_name: str) -> str:
        default_name = next(iter(self._accounts), "default")
        with self._meta_lock:
            return self._session_accounts.get(session_name, default_name)

    def register_session_account(self, session_name: str, account_name: str) -> None:
        if not session_name or session_name.strip() == "?":
            return
        with self._meta_lock:
            self._session_accounts[session_name] = account_name

    def list_all_sessions(self) -> list[ColabSession]:
        slots = self._slots()

        def fetch(slot: _AccountSlot) -> list[ColabSession]:
            try:
                return slot.cli.list_sessions()
            except ColabTransientError as exc:
                # A failed account must never look like "zero sessions".
                raise ColabTransientError(f"account {slot.name}: {exc}") from exc

        if len(slots) == 1:
            listed = [fetch(slots[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(slots))) as pool:
                # map() yields in submission order and re-raises the first
                # failure, so one unreachable account fails the whole call.
                listed = [list(items) for items in pool.map(fetch, slots)]
        combined: list[ColabSession] = []
        for slot, sessions in zip(slots, listed, strict=True):
            for session in sessions:
                self.register_session_account(session.name, slot.name)
                if session.account != slot.name:
                    session = replace(session, account=slot.name)
                combined.append(session)
        return combined

    def get_all_usage(self) -> dict[str, ColabUsage]:
        slots = self._slots()

        def fetch(slot: _AccountSlot) -> tuple[str, ColabUsage | None, str | None]:
            try:
                return slot.name, slot.cli.get_usage(), None
            except Exception as exc:
                return slot.name, None, redact(str(exc))

        if len(slots) == 1:
            results = [fetch(slots[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(slots))) as pool:
                results = list(pool.map(fetch, slots))
        usages: dict[str, ColabUsage] = {}
        for name, usage, error in results:
            if usage is None:
                self.logger.warning("usage unavailable for account %s: %s", name, error or "")
                continue
            usages[name] = usage
        return usages

    def _note_account_tier_failure(self, account_name: str, tier: str) -> None:
        with self._meta_lock:
            self._account_tier_cooldown[(account_name, tier.upper())] = (
                self._clock() + self.account_tier_cooldown_seconds
            )

    def _clear_account_tier_failure(self, account_name: str, tier: str) -> None:
        with self._meta_lock:
            self._account_tier_cooldown.pop((account_name, tier.upper()), None)

    def _ordered_accounts(
        self,
        healthy_slots: list[_AccountSlot],
        tier: str,
        account_balances: dict[str, float],
        policy: str,
        now: float,
        *,
        active_counts: dict[str, int] | None = None,
        rr_cursor: int = 0,
    ) -> list[_AccountSlot]:
        with self._meta_lock:
            cooling = {
                name
                for (name, cooling_tier), until in self._account_tier_cooldown.items()
                if cooling_tier == tier.upper() and until > now
            }
        cursor = (
            rr_cursor % len(healthy_slots) if (policy == "round_robin" and healthy_slots) else 0
        )
        rotated = healthy_slots[cursor:] + healthy_slots[:cursor]
        indices = {name: index for index, name in enumerate(self._accounts)}
        live_counts = active_counts or {}

        def sort_key(slot: _AccountSlot) -> tuple:
            managed = int(live_counts.get(slot.name, 0))
            tie_break = (slot.priority, managed, indices.get(slot.name, 0))
            if policy == "priority":
                return (slot.name in cooling, *tie_break)
            if policy == "round_robin":
                return (slot.name in cooling, 0)
            balance = account_balances.get(slot.name)
            # Unknown balances sort after every known reading, including zero.
            return (
                slot.name in cooling,
                0 if balance is not None else 1,
                -(balance or 0.0),
                *tie_break,
            )

        return sorted(rotated, key=sort_key)

    def spin_up_worker(  # type: ignore[override]
        self,
        resource: dict,
        worker_prefix: str,
        queue_name: str,
        task_id: str,
    ) -> str | None:
        """Allocate the first admissible account and tier, then bootstrap it."""
        tiers = self.resolve_tiers(resource)
        policy = self._allocation_policy(resource)
        snapshot = self._collect_account_snapshot()
        now = self._clock()
        rr_cursor = 0
        if policy.selection_policy == "round_robin" and snapshot.healthy:
            with self._meta_lock:
                rr_cursor = self._rr_cursor
                self._rr_cursor += 1
        failures = _AllocationFailures()
        for tier in tiers:
            ordered = self._ordered_accounts(
                snapshot.healthy,
                tier.upper(),
                policy.account_balances,
                policy.selection_policy,
                now,
                active_counts=snapshot.active_managed,
                rr_cursor=rr_cursor,
            )
            for slot in ordered:
                if not self._account_admits_tier(slot, tier, policy, snapshot):
                    continue
                session_name = self.make_session_name(tier, snapshot.existing)
                # A failover retry on another account must get a fresh name.
                snapshot.existing.add(session_name)
                worker_id = self.build_worker_id(worker_prefix, tier, session_name, resource)
                attempt = self._allocate_on_account(
                    slot=slot,
                    session_name=session_name,
                    tier=tier,
                    worker_id=worker_id,
                    resource=resource,
                    queue_name=queue_name,
                    task_id=task_id,
                    before_endpoints=snapshot.before_endpoints[slot.name],
                    high_mem=(not is_tpu_tier(tier)) and tier.upper() in policy.high_mem_tiers,
                )
                if attempt.session_name:
                    return attempt.session_name
                if not self._record_failed_attempt(attempt, slot, tier, failures):
                    return None
        if failures.last_transient is not None and not failures.non_transient:
            raise failures.last_transient
        self.logger.error("all accelerator tiers failed allocation: %s", ", ".join(tiers))
        return None

    def _allocation_policy(self, resource: dict) -> _AllocationPolicy:
        """Normalize resource-scoped admission settings once per allocation."""
        configured_high_mem = resource.get("high_mem_tiers") or self.high_mem_tiers
        return _AllocationPolicy(
            resource=resource,
            account_balances=dict(resource.get("account_balances") or {}),
            min_cu_balance=float(resource.get("min_cu_balance") or 0.0),
            tier_floors={
                str(key).upper(): float(value)
                for key, value in dict(resource.get("tier_min_cu_balance") or {}).items()
            },
            resource_limits={
                str(key).upper(): int(value)
                for key, value in dict(resource.get("tier_limits") or {}).items()
            },
            selection_policy=str(
                resource.get("account_selection_policy") or self.account_selection_policy
            ),
            high_mem_tiers={str(tier).upper() for tier in configured_high_mem},
        )

    def _collect_account_snapshot(self) -> _AccountSnapshot:
        """Count every account's sessions, refusing allocation on unknown caps."""
        snapshot = _AccountSnapshot()
        first_transient: ColabTransientError | None = None
        for slot in self._slots():
            try:
                sessions = slot.cli.list_sessions()
            except ColabTransientError as exc:
                self.logger.error(
                    "refusing to allocate on account %s: colab sessions failed, cap is unknown",
                    slot.name,
                )
                if first_transient is None:
                    first_transient = exc
                continue
            snapshot.healthy.append(slot)
            snapshot.before_endpoints[slot.name] = {
                session.endpoint_id for session in sessions if session.endpoint_id
            }
            snapshot.active_by_tier[slot.name] = Counter(
                session.hardware.strip().upper() for session in sessions
            )
            snapshot.active_tpu[slot.name] = _count_tpu(sessions)
            # Every active GPU session counts, managed or not.
            snapshot.active_gpu[slot.name] = len(sessions) - snapshot.active_tpu[slot.name]
            snapshot.active_managed[slot.name] = sum(
                1 for session in sessions if session.name.startswith(self.session_prefix)
            )
            for session in sessions:
                snapshot.existing.add(session.name)
                self.register_session_account(session.name, slot.name)
        if not snapshot.healthy:
            self.logger.error("refusing to allocate: colab sessions failed, cap is unknown")
            raise first_transient  # type: ignore[misc]
        return snapshot

    def _account_admits_tier(
        self,
        slot: _AccountSlot,
        tier: str,
        policy: _AllocationPolicy,
        snapshot: _AccountSnapshot,
    ) -> bool:
        """Check one account's balance, tier cap, and accelerator-family cap."""
        multi = self.is_multi_account
        want_tier = tier.upper()
        balance = policy.account_balances.get(slot.name)
        if balance is not None:
            floor = max(policy.min_cu_balance, policy.tier_floors.get(want_tier, 0.0))
            if floor > 0 and balance < floor:
                self.logger.info(
                    "skipping %s on account %s: balance %.2f CU < floor %.2f",
                    tier,
                    slot.name,
                    balance,
                    floor,
                )
                return False
        # A standalone driver passes its limits in the resource; a multi-account
        # pool carries them per slot.
        limits = {**policy.resource_limits, **slot.tier_limits}
        gpu_cap, tpu_cap = slot.max_gpu, slot.max_tpu
        if not multi:
            gpu_cap = policy.resource.get("max_account_gpu", gpu_cap)
            tpu_cap = policy.resource.get("max_account_tpu", tpu_cap)
        tier_cap = limits.get(want_tier)
        if tier_cap is not None and snapshot.active_by_tier[slot.name][want_tier] >= tier_cap:
            self.logger.info(
                "skipping %s%s: active %s sessions %s >= tier limit %s",
                tier,
                f" on account {slot.name}" if multi else "",
                want_tier,
                snapshot.active_by_tier[slot.name][want_tier],
                tier_cap,
            )
            return False
        suffix = f" on account {slot.name}" if multi else ""
        if (
            not is_tpu_tier(tier)
            and gpu_cap is not None
            and snapshot.active_gpu[slot.name] >= gpu_cap
        ):
            self.logger.info(
                "skipping %s%s: active GPU sessions %s >= max_account_gpu %s",
                tier,
                suffix,
                snapshot.active_gpu[slot.name],
                gpu_cap,
            )
            return False
        if is_tpu_tier(tier) and tpu_cap is not None and snapshot.active_tpu[slot.name] >= tpu_cap:
            self.logger.info(
                "skipping %s%s: active TPU sessions %s >= max_account_tpu %s",
                tier,
                suffix,
                snapshot.active_tpu[slot.name],
                tpu_cap,
            )
            return False
        return True

    def _allocate_on_account(
        self,
        *,
        slot: _AccountSlot,
        session_name: str,
        tier: str,
        worker_id: str,
        resource: dict,
        queue_name: str,
        task_id: str,
        before_endpoints: set[str],
        high_mem: bool,
    ) -> _AllocationAttempt:
        """Create and bootstrap one session; classify failures for the retry loop."""
        try:
            slot.cli.create_session(session_name, tier, high_mem=high_mem)
        except ColabTransientError as exc:
            self._handle_create_failure(slot, session_name, tier, before_endpoints)
            return _AllocationAttempt(failure="transient", error=exc)
        except Exception as exc:
            self._handle_create_failure(slot, session_name, tier, before_endpoints)
            kind = "allocation" if _is_allocation_failure(exc) else "create"
            return _AllocationAttempt(failure=kind, error=exc)
        self._clear_account_tier_failure(slot.name, tier)
        # Register before bootstrap so even failed-bootstrap cleanup reaches the
        # account that owns the new session.
        self.register_session_account(session_name, slot.name)
        queues = self.resolve_queues_for_tier(resource, tier, queue_name)
        try:
            self._bootstrap(
                session_name=session_name,
                worker_id=worker_id,
                tier=tier,
                queues=queues,
                task_id=task_id or "",
                cli=slot.cli,
            )
        except Exception as exc:
            self.logger.error("bootstrap failed for %s: %s", session_name, redact(str(exc)))
            try:
                self.spin_down_worker(session_name)
            except Exception as cleanup_exc:
                self.logger.error(
                    "failed to clean up %s after bootstrap error: %s",
                    session_name,
                    redact(str(cleanup_exc)),
                )
            if isinstance(exc, ColabTransientError):
                raise
            return _AllocationAttempt(failure="bootstrap", error=exc)
        self.keepalive_manager.start(session_name)
        meta = {
            "session_name": session_name,
            "worker_id": worker_id,
            "tier": tier,
            "accelerator_type": "tpu" if is_tpu_tier(tier) else "gpu",
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "queues": list(queues),
            "task_id": task_id or "",
            "account": slot.name,
            "pool": (resource or {}).get("pool_name"),
        }
        with self._meta_lock:
            self.last_metadata = dict(meta)
            self._metadata_by_session[session_name] = dict(meta)
        if self.is_multi_account:
            self.logger.info(
                "allocated %s tier %s account %s worker %s",
                session_name,
                tier,
                slot.name,
                worker_id,
            )
        else:
            self.logger.info("allocated %s tier %s worker %s", session_name, tier, worker_id)
        return _AllocationAttempt(session_name=session_name)

    def _record_failed_attempt(
        self,
        attempt: _AllocationAttempt,
        slot: _AccountSlot,
        tier: str,
        failures: _AllocationFailures,
    ) -> bool:
        """Log and account for a failure; return whether allocation may continue."""
        multi = self.is_multi_account
        error = attempt.error
        assert error is not None
        if attempt.failure == "transient":
            if not multi:
                raise error
            self.logger.warning(
                "transient colab error for tier %s on account %s: %s; trying next account",
                tier,
                slot.name,
                redact(str(error)),
            )
            failures.last_transient = error
            return True
        if attempt.failure == "allocation":
            self._note_account_tier_failure(slot.name, tier)
            if multi:
                self.logger.info(
                    "allocation failed for tier %s on account %s (%s); trying next",
                    tier,
                    slot.name,
                    redact(str(error)),
                )
            else:
                self.logger.info(
                    "allocation failed for tier %s (%s); trying next tier",
                    tier,
                    redact(str(error)),
                )
            return True
        failures.non_transient = True
        if attempt.failure == "create":
            self.logger.error(
                "colab new failed for tier %s on account %s: %s",
                tier,
                slot.name,
                redact(str(error)),
            )
            if multi:
                self._note_account_tier_failure(slot.name, tier)
                return True
        return multi

    def _handle_create_failure(
        self,
        slot: _AccountSlot,
        session_name: str,
        tier: str,
        before_endpoints: set[str],
    ) -> None:
        """Clean what the failed create left behind, or keep watching for it."""
        cleaned = self._cleanup_post_create_orphan(
            session_name=session_name,
            tier=tier,
            before_endpoints=before_endpoints,
            cli=slot.cli,
            account_name=slot.name,
        )
        self._watch_delayed_orphan(session_name, tier, before_endpoints, cleaned, account=slot.name)

    def spin_down_worker(self, instance_id: str) -> None:
        """Stop one managed session. Non-managed ids never reach ``colab stop``."""
        self.last_stop_verified = False
        if not instance_id or not str(instance_id).startswith(self.session_prefix):
            raise ValueError(
                f"refusing to stop non-managed session {instance_id!r}; "
                f"prefix guard requires {self.session_prefix!r}"
            )
        if _UNSAFE_ID.search(instance_id):
            raise ValueError(f"refusing unsafe session id {instance_id!r}")
        self.keepalive_manager.stop(instance_id)
        cli = self.cli_for_session(instance_id)
        try:
            cli.stop_session(instance_id)
        except Exception as exc:
            self.logger.error("colab stop failed for %s: %s", instance_id, redact(str(exc)))
        self._verify_stopped(instance_id, cli=cli)

    def resolve_tiers(self, resource: dict | None) -> list[str]:
        resource = resource or {}
        if resource.get("tier_fallback"):
            return [str(tier).upper() for tier in resource["tier_fallback"]]
        if resource.get("gpu_tier"):
            return [str(resource["gpu_tier"]).upper()]
        return []

    def session_metadata(self, session_name: str) -> dict[str, Any]:
        with self._meta_lock:
            found = self._metadata_by_session.get(session_name)
            if found is not None:
                return dict(found)
            last = self.last_metadata
            if isinstance(last, dict) and last.get("session_name") == session_name:
                return dict(last)
            return dict(last) if isinstance(last, dict) else {}

    def resolve_queues_for_tier(
        self,
        resource: dict | None,
        tier: str,
        queue_name: str,
    ) -> list[str]:
        """Choose daemon queues only after the assigned tier is known.

        The caller builds ``resource["tier_queues"]`` as tier -> queues from the
        pool layout, so a worker never receives a queue of the other
        accelerator family. Without an entry for this tier, the resource's
        plain queue list is used.
        """
        resource = resource or {}
        mapping = resource.get("tier_queues")
        normalized = {
            str(key).upper(): [str(item) for item in value]
            for key, value in dict(mapping or {}).items()
        }
        selected = normalized.get(str(tier).upper())
        if selected:
            return selected
        return self.resolve_queues(resource, queue_name)

    def resolve_queues(self, resource: dict | None, queue_name: str) -> list[str]:
        resource = resource or {}
        queues = [str(queue) for queue in resource.get("queues") or []]
        if queue_name and queue_name not in queues:
            queues.append(queue_name)
        return queues

    def make_session_name(self, tier: str, existing: set[str] | None = None) -> str:
        taken = existing or set()
        stem = self.session_prefix.rstrip("-")
        for _ in range(8):
            name = f"{stem}-{tier.lower()}-{secrets.token_hex(3)}"
            if (
                name not in taken
                and name.startswith(self.session_prefix)
                and ":" not in name
                and "/" not in name
            ):
                return name
        raise RuntimeError("failed to generate a unique colon-free session name")

    def build_worker_id(
        self,
        worker_prefix: str,
        tier: str,
        session_name: str,
        resource: dict | None = None,
    ) -> str:
        resource = resource or {}
        resource_name = str(resource.get("resource_name") or self.resource_name)
        tpu_name = str(resource.get("tpu_resource_name") or self.tpu_resource_name)
        parts = [part for part in (worker_prefix or "").split(":") if part]
        if len(parts) >= 2:
            prefix, name = parts[0], parts[1]
            if is_tpu_tier(tier) and name == resource_name:
                # TPU workers must never be labeled with the GPU resource name.
                name = tpu_name
        else:
            prefix = worker_prefix or self.workers_prefix
            name = tpu_name if is_tpu_tier(tier) else resource_name
        worker_id = f"{prefix}:{name}:{tier}:{session_name}"
        parsed = WorkerId(worker_id)
        if parsed.cloud_id != session_name:
            raise ValueError(f"worker id {worker_id!r} is not WorkerId-compatible")
        return worker_id

    def _bootstrap(
        self,
        *,
        session_name: str,
        worker_id: str,
        tier: str,
        queues: list[str],
        task_id: str,
        cli: ColabCLI | None = None,
    ) -> None:
        cli = cli or self.cli_for_session(session_name)
        api_server = self.worker_api_server or self.api_server
        web_server = self.worker_web_server or self.web_server
        files_server = self.worker_files_server or self.files_server
        created_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        tpu = is_tpu_tier(tier)
        metadata = {
            "session_name": session_name,
            "worker_id": worker_id,
            "tier": tier,
            "accelerator_type": "tpu" if tpu else "gpu",
            "created_at_utc": created_at_utc,
            "task_id": task_id,
            "queues": queues,
        }
        conf_text = render_clearml_conf(
            api_server=api_server,
            web_server=web_server,
            files_server=files_server,
            access_key=self.access_key or "",
            secret_key=self.secret_key or "",
            git_user=self.git_user or "",
            git_pass=self.git_pass or "",
            extra_clearml_conf=self.extra_clearml_conf or "",
        )
        # A non-empty task_id is recorded for single-task AutoScaler compatibility.
        # The daemon watches the priority queues and claims the task; we do not
        # also invoke ``execute``, which could run it twice.
        data_env = self._data_env()
        prefetch = None
        if self.enable_data_prefetch:
            prefetch = {
                "package_spec": self.data_prefetch_package_spec,
                "install_aria2": bool(self.data_install_aria2),
                "launch": _prefetch_daemon_launch(
                    queues,
                    worker_id=worker_id,
                    cache_root=self.data_cache_root,
                    mount_root=self.data_mount_root,
                    min_free_gb=self.data_min_free_gb,
                    min_free_pct=self.data_min_free_pct,
                    max_cache_gb=self.data_max_cache_gb,
                    connections=self.data_download_connections,
                    poll_interval=self.data_prefetch_poll_interval_seconds,
                    lookahead=self.data_prefetch_lookahead,
                    use_aria2=bool(self.data_install_aria2),
                    data_env=data_env,
                ),
            }
        script = render_bootstrap_script(
            conf_text=conf_text,
            extra_bash=self.extra_vm_bash_script or "",
            launch_bash=_daemon_launch(
                worker_id,
                session_name,
                queues,
                data_env=data_env,
                cpu_only=tpu,
                extra_env={"PJRT_DEVICE": "TPU"} if tpu else None,
            ),
            metadata=metadata,
            prefetch=prefetch,
        )
        path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                prefix="colab-bootstrap-",
                delete=False,
                encoding="utf-8",
            ) as handle:
                handle.write(script)
                path = handle.name
            os_mode = 0o600
            Path(path).chmod(os_mode)
            cli.exec_file(
                session_name,
                path,
                exec_timeout=self.bootstrap_exec_timeout,
                os_timeout=self.bootstrap_os_timeout,
            )
        finally:
            if path is not None:
                Path(path).unlink(missing_ok=True)

    def _verify_stopped(self, instance_id: str, *, cli: ColabCLI | None = None) -> None:
        """Set ``last_stop_verified`` only when a successful listing omits the id."""
        cli = cli or self.cli_for_session(instance_id)
        self.last_stop_verified = False
        try:
            sessions = cli.list_sessions()
        except ColabTransientError as exc:
            self.logger.error(
                "cannot verify stop of %s: %s",
                instance_id,
                redact(str(exc)),
            )
            return
        if not _listed(sessions, instance_id):
            self.last_stop_verified = True
            return
        self.logger.warning("session %s still listed after stop; retrying once", instance_id)
        try:
            cli.stop_session(instance_id)
        except Exception as exc:
            self.logger.error(
                "colab stop retry failed for %s: %s",
                instance_id,
                redact(str(exc)),
            )
        try:
            sessions = cli.list_sessions()
        except ColabTransientError as exc:
            self.logger.error(
                "cannot verify stop of %s after retry: %s",
                instance_id,
                redact(str(exc)),
            )
            return
        if _listed(sessions, instance_id):
            self.logger.error("session %s still listed after stop retry", instance_id)
            return
        self.last_stop_verified = True

    @classmethod
    def from_config(cls, config: dict) -> ColabDriver:
        """Build a driver from a ClearML autoscaler dict or this project's mapping.

        A live ``Session()`` is used only when the dict does not already carry
        API hosts. Tests and the pool scaler pass hosts explicitly so importing
        the scaler never dials ClearML just to construct the driver.
        """
        if not isinstance(config, dict):
            raise TypeError("ColabDriver.from_config expects a dict")
        if "hyper_params" in config or "configurations" in config:
            return cls._from_clearml_dict(config)
        from .config import config_from_mapping

        return cls.from_scaler_config(config_from_mapping(config, environ={}))

    @classmethod
    def from_scaler_config(cls, config: Any, **overrides: Any) -> ColabDriver:
        values = dict(
            git_user=config.git_user,
            git_pass=config.git_pass,
            extra_clearml_conf=config.extra_clearml_conf,
            api_server=config.api_server,
            web_server=config.web_server,
            files_server=config.files_server,
            access_key=config.access_key,
            secret_key=config.secret_key,
            auth_token=config.auth_token,
            extra_vm_bash_script=config.extra_vm_bash_script,
            docker_image=config.docker_image,
            tags=config.tags,
            session=None,
            worker_api_server=config.worker_api_server,
            worker_web_server=config.worker_web_server,
            worker_files_server=config.worker_files_server,
            colab_bin=config.colab_bin,
            auth_mode=config.auth_mode,
            session_prefix=config.session_prefix,
            workers_prefix=config.workers_prefix,
            resource_name=config.resource_name,
            tier_limits=dict(config.tier_limits),
            high_mem_tiers=list(config.high_mem_tiers),
            max_account_gpu=config.max_account_gpu,
            min_cu_balance=float(config.min_cu_balance),
            tier_min_cu_balance=dict(config.tier_min_cu_balance),
            bootstrap_exec_timeout=config.bootstrap_exec_timeout_seconds,
            bootstrap_os_timeout=config.bootstrap_os_timeout_seconds,
            keepalive_tick_seconds=config.keepalive_tick_seconds,
            keepalive_rotate_seconds=config.keepalive_rotate_seconds,
            keepalive_exec_timeout_seconds=config.keepalive_exec_timeout_seconds,
            keepalive_os_timeout_seconds=config.keepalive_os_timeout_seconds,
            tpu_resource_name=str(getattr(config, "tpu_resource_name", "tpu")),
            max_account_tpu=config.max_account_tpu,
            create_request_timeout_seconds=float(
                getattr(config, "create_request_timeout_seconds", 300.0)
            ),
            orphan_cleanup_delay_seconds=float(
                getattr(config, "orphan_cleanup_delay_seconds", 60.0)
            ),
            accounts=config.resolved_accounts() if config.accounts else [],
            account_selection_policy=str(
                getattr(config, "account_selection_policy", "highest_balance")
            ),
            enable_data_prefetch=bool(getattr(config, "enable_data_prefetch", False)),
            data_cache_root=str(getattr(config, "data_cache_root", "/content/clearml_data_cache")),
            data_mount_root=str(getattr(config, "data_mount_root", "/data")),
            data_min_free_gb=float(getattr(config, "data_min_free_gb", 25.0)),
            data_min_free_pct=float(getattr(config, "data_min_free_pct", 15.0)),
            data_max_cache_gb=float(getattr(config, "data_max_cache_gb", 0.0)),
            data_download_connections=int(getattr(config, "data_download_connections", 16)),
            data_prefetch_poll_interval_seconds=float(
                getattr(config, "data_prefetch_poll_interval_seconds", 15.0)
            ),
            data_prefetch_lookahead=int(getattr(config, "data_prefetch_lookahead", 3)),
            data_prefetch_package_spec=str(
                getattr(
                    config,
                    "data_prefetch_package_spec",
                    "git+https://github.com/rxho/clearml-colab-autoscaler.git",
                )
            ),
            data_install_aria2=bool(getattr(config, "data_install_aria2", True)),
            data_local_map=dict(getattr(config, "data_local_map", {}) or {}),
            data_local_search_dirs=list(getattr(config, "data_local_search_dirs", []) or []),
        )
        values.update(overrides)
        return cls(**values)

    @classmethod
    def _from_clearml_dict(cls, config: dict) -> ColabDriver:
        hyper = config.get("hyper_params") or {}
        configurations = config.get("configurations") or {}
        opts: dict[str, Any] = {
            "git_user": hyper.get("git_user", config.get("git_user", "")),
            "git_pass": hyper.get("git_pass", config.get("git_pass", "")),
            "extra_clearml_conf": configurations.get(
                "extra_clearml_conf",
                config.get("extra_clearml_conf", ""),
            ),
            "extra_vm_bash_script": configurations.get(
                "extra_vm_bash_script",
                config.get("extra_vm_bash_script", ""),
            ),
            "docker_image": hyper.get(
                "default_docker_image",
                config.get("docker_image", ""),
            ),
            "tags": hyper.get("tags", config.get("tags", "")),
            "api_server": config.get("api_server", ""),
            "web_server": config.get("web_server", ""),
            "files_server": config.get("files_server", ""),
            "access_key": config.get("access_key", ""),
            "secret_key": config.get("secret_key", ""),
            "auth_token": config.get("auth_token", ""),
            "session": None,
        }
        if not opts["api_server"]:
            opts.update(_session_endpoints())
        for key in (
            "worker_api_server",
            "worker_web_server",
            "worker_files_server",
            "colab_bin",
            "auth_mode",
            "session_prefix",
            "workers_prefix",
            "resource_name",
            "tpu_resource_name",
            "tier_limits",
            "high_mem_tiers",
            "max_account_gpu",
            "max_account_tpu",
            "min_cu_balance",
            "tier_min_cu_balance",
            "create_request_timeout_seconds",
            "orphan_cleanup_delay_seconds",
        ):
            if key in config and config[key] is not None:
                opts[key] = config[key]
            elif key in hyper and hyper[key] is not None:
                opts[key] = hyper[key]
        if "workers_prefix" in hyper and "workers_prefix" not in opts:
            opts["workers_prefix"] = hyper["workers_prefix"]
        return cls(**opts)


def _session_endpoints() -> dict[str, Any]:
    """Last-resort host lookup for stock AutoScaler configs that omit URLs."""
    try:
        from clearml.backend_api import Session
        from clearml.backend_api.session.defs import ENV_AUTH_TOKEN
    except Exception as exc:
        logger.warning("ClearML Session import failed: %s", redact(str(exc)))
        return {}
    try:
        session = Session()
    except Exception as exc:
        logger.warning("ClearML Session unavailable: %s", redact(str(exc)))
        return {}
    return {
        "session": session,
        "api_server": session.get_api_server_host(),
        "web_server": session.get_app_server_host(),
        "files_server": session.get_files_server_host(),
        "access_key": session.access_key or "",
        "secret_key": session.secret_key or "",
        "auth_token": ENV_AUTH_TOKEN.get() or "",
    }


def _listed(sessions: list[ColabSession], instance_id: str) -> bool:
    return any(session.name == instance_id for session in sessions)
