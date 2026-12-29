"""YAML + environment configuration for the Colab pool autoscaler."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .colab_cli import is_tpu_tier
from .keepalive import validate_keepalive_timeouts
from .redact import register_secrets


@dataclass(frozen=True)
class ColabAccountConfig:
    name: str
    credentials_file: str = ""
    config_path: str = ""
    auth_mode: str = ""
    tier_limits: dict[str, int] = field(default_factory=dict)
    max_gpu: int | None = None
    max_tpu: int | None = None
    priority: int = 0
    enabled: bool = True


@dataclass
class PoolConfig:
    """One pool: the queues it owns and the Colab tiers that serve them.

    ``queues`` are served in order of pool declaration. ``tiers`` are tried
    in order when the pool needs a new runtime and must all belong to one
    accelerator family. ``extra_queues`` are listened to after ``queues``, so
    an idle worker of this pool can drain another pool's work.
    """

    name: str
    queues: list[str]
    tiers: list[str]
    extra_queues: list[str] = field(default_factory=list)
    max_workers: int | None = None
    idle_timeout_minutes: float | None = None
    min_cu_balance: float | None = None

    def is_tpu(self) -> bool:
        return any(is_tpu_tier(tier) for tier in self.tiers)

    def worker_queues(self) -> list[str]:
        """Primary queues first, then the extra ones, without duplicates."""
        return list(dict.fromkeys([*self.queues, *self.extra_queues]))


WEBHOOK_FORMATS = frozenset({"generic", "slack", "discord", "feishu"})


class ConfigError(ValueError):
    """Raised when a config file or override is invalid."""


_FIELD_NAMES = {
    "api_server",
    "web_server",
    "files_server",
    "worker_api_server",
    "worker_web_server",
    "worker_files_server",
    "access_key",
    "secret_key",
    "auth_token",
    "git_user",
    "git_pass",
    "extra_clearml_conf",
    "extra_vm_bash_script",
    "docker_image",
    "tags",
    "colab_bin",
    "auth_mode",
    "accounts",
    "account_selection_policy",
    "session_prefix",
    "workers_prefix",
    "resource_name",
    "tier_limits",
    "high_mem_tiers",
    "max_account_gpu",
    "max_workers",
    "pools",
    "high_priority_queues",
    "preemptible_queues",
    "preemptible_tag",
    "enable_preemption",
    "preemption_wait_seconds",
    "free_worker_grace_seconds",
    "min_queue_wait_seconds",
    "worker_online_timeout_seconds",
    "boot_grace_seconds",
    "spin_up_cooldown_seconds",
    "max_alloc_backoff_seconds",
    "idle_timeout_minutes",
    "tier_min_cu_balance",
    "enable_gpu_upgrade",
    "upgrade_queue",
    "upgrade_tag",
    "upgrade_from_tiers",
    "upgrade_to_tiers",
    "upgrade_probe_interval_seconds",
    "upgrade_min_runtime_seconds",
    "upgrade_stop_grace_seconds",
    "upgrade_verify_seconds",
    "max_worker_age_hours",
    "poll_interval_seconds",
    "enable_monitor",
    "monitor_interval_seconds",
    "monitor_project",
    "monitor_task_name",
    "min_cu_balance",
    "warm_idle_alert_minutes",
    "underutil_gpu_pct",
    "underutil_power_pct",
    "underutil_alert_minutes",
    "tier_tdp_watts",
    "tier_cu_per_hour",
    "tpu_resource_name",
    "max_account_tpu",
    "orphan_recovery_mode",
    "async_spin_up",
    "create_request_timeout_seconds",
    "orphan_cleanup_delay_seconds",
    "ghost_worker_grace_seconds",
    "max_orphan_recoveries",
    "metrics_port",
    "metrics_bind",
    "health_stale_seconds",
    "webhook_url",
    "webhook_format",
    "webhook_cooldown_seconds",
    "webhook_timeout_seconds",
    "monitor_forward_logs",
    "enable_data_prefetch",
    "data_cache_root",
    "data_mount_root",
    "data_min_free_gb",
    "data_min_free_pct",
    "data_max_cache_gb",
    "data_download_connections",
    "data_prefetch_poll_interval_seconds",
    "data_prefetch_lookahead",
    "data_prefetch_package_spec",
    "data_install_aria2",
    "data_local_map",
    "data_local_search_dirs",
    "keepalive_tick_seconds",
    "keepalive_rotate_seconds",
    "keepalive_exec_timeout_seconds",
    "keepalive_os_timeout_seconds",
    "keepalive_max_consecutive_misses",
    "bootstrap_exec_timeout_seconds",
    "bootstrap_os_timeout_seconds",
    "state_dir",
}

# Nested YAML key -> dataclass field. Unknown keys are rejected.
_SECTIONS: dict[str, dict[str, str]] = {
    "clearml": {
        "api_server": "api_server",
        "web_server": "web_server",
        "files_server": "files_server",
        "worker_api_server": "worker_api_server",
        "worker_web_server": "worker_web_server",
        "worker_files_server": "worker_files_server",
        "access_key": "access_key",
        "secret_key": "secret_key",
        "auth_token": "auth_token",
        "git_user": "git_user",
        "git_pass": "git_pass",
        "extra_clearml_conf": "extra_clearml_conf",
        "workers_prefix": "workers_prefix",
        "docker_image": "docker_image",
        "tags": "tags",
    },
    "colab": {
        "bin": "colab_bin",
        "colab_bin": "colab_bin",
        "auth_mode": "auth_mode",
        "accounts": "accounts",
        "session_prefix": "session_prefix",
        "resource_name": "resource_name",
        "tier_limits": "tier_limits",
        "high_mem_tiers": "high_mem_tiers",
        "max_account_gpu": "max_account_gpu",
        "tpu_resource_name": "tpu_resource_name",
        "max_account_tpu": "max_account_tpu",
        "create_request_timeout_seconds": "create_request_timeout_seconds",
        "extra_vm_bash_script": "extra_vm_bash_script",
    },
    "scaler": {
        "max_workers": "max_workers",
        "high_priority_queues": "high_priority_queues",
        "preemptible_queues": "preemptible_queues",
        "preemptible_tag": "preemptible_tag",
        "enable_preemption": "enable_preemption",
        "preemption_wait_seconds": "preemption_wait_seconds",
        "free_worker_grace_seconds": "free_worker_grace_seconds",
        "min_queue_wait_seconds": "min_queue_wait_seconds",
        "worker_online_timeout_seconds": "worker_online_timeout_seconds",
        "boot_grace_seconds": "boot_grace_seconds",
        "spin_up_cooldown_seconds": "spin_up_cooldown_seconds",
        "max_alloc_backoff_seconds": "max_alloc_backoff_seconds",
        "idle_timeout_minutes": "idle_timeout_minutes",
        "tier_min_cu_balance": "tier_min_cu_balance",
        "enable_gpu_upgrade": "enable_gpu_upgrade",
        "upgrade_queue": "upgrade_queue",
        "upgrade_tag": "upgrade_tag",
        "upgrade_from_tiers": "upgrade_from_tiers",
        "upgrade_to_tiers": "upgrade_to_tiers",
        "upgrade_probe_interval_seconds": "upgrade_probe_interval_seconds",
        "upgrade_min_runtime_seconds": "upgrade_min_runtime_seconds",
        "upgrade_stop_grace_seconds": "upgrade_stop_grace_seconds",
        "upgrade_verify_seconds": "upgrade_verify_seconds",
        "max_worker_age_hours": "max_worker_age_hours",
        "poll_interval_seconds": "poll_interval_seconds",
        "enable_monitor": "enable_monitor",
        "monitor_interval_seconds": "monitor_interval_seconds",
        "monitor_project": "monitor_project",
        "monitor_task_name": "monitor_task_name",
        "min_cu_balance": "min_cu_balance",
        "warm_idle_alert_minutes": "warm_idle_alert_minutes",
        "underutil_gpu_pct": "underutil_gpu_pct",
        "underutil_power_pct": "underutil_power_pct",
        "underutil_alert_minutes": "underutil_alert_minutes",
        "tier_tdp_watts": "tier_tdp_watts",
        "tier_cu_per_hour": "tier_cu_per_hour",
        "orphan_recovery_mode": "orphan_recovery_mode",
        "async_spin_up": "async_spin_up",
        "account_selection_policy": "account_selection_policy",
        "orphan_cleanup_delay_seconds": "orphan_cleanup_delay_seconds",
        "ghost_worker_grace_seconds": "ghost_worker_grace_seconds",
        "max_orphan_recoveries": "max_orphan_recoveries",
        "metrics_port": "metrics_port",
        "metrics_bind": "metrics_bind",
        "health_stale_seconds": "health_stale_seconds",
        "webhook_url": "webhook_url",
        "webhook_format": "webhook_format",
        "webhook_cooldown_seconds": "webhook_cooldown_seconds",
        "webhook_timeout_seconds": "webhook_timeout_seconds",
        "monitor_forward_logs": "monitor_forward_logs",
        "state_dir": "state_dir",
    },
    "data_cache": {
        "enable_prefetch": "enable_data_prefetch",
        "cache_root": "data_cache_root",
        "mount_root": "data_mount_root",
        "min_free_gb": "data_min_free_gb",
        "min_free_pct": "data_min_free_pct",
        "max_cache_gb": "data_max_cache_gb",
        "connections": "data_download_connections",
        "poll_interval_seconds": "data_prefetch_poll_interval_seconds",
        "lookahead": "data_prefetch_lookahead",
        "package_spec": "data_prefetch_package_spec",
        "install_aria2": "data_install_aria2",
        "local_map": "data_local_map",
        "local_search_dirs": "data_local_search_dirs",
    },
    "keepalive": {
        "tick_seconds": "keepalive_tick_seconds",
        "rotate_seconds": "keepalive_rotate_seconds",
        "exec_timeout_seconds": "keepalive_exec_timeout_seconds",
        "os_timeout_seconds": "keepalive_os_timeout_seconds",
        "max_consecutive_misses": "keepalive_max_consecutive_misses",
    },
    "bootstrap": {
        "exec_timeout_seconds": "bootstrap_exec_timeout_seconds",
        "os_timeout_seconds": "bootstrap_os_timeout_seconds",
    },
}

# Standard ClearML variables, plus COLAB_SCALER_<FIELD> for every dataclass field.
_CLEARML_ENV = {
    "CLEARML_COLAB_CREATE_REQUEST_TIMEOUT": "create_request_timeout_seconds",
    "CLEARML_COLAB_ORPHAN_CLEANUP_DELAY_SECONDS": "orphan_cleanup_delay_seconds",
    "CLEARML_API_HOST": "api_server",
    "CLEARML_WEB_HOST": "web_server",
    "CLEARML_FILES_HOST": "files_server",
    "CLEARML_API_ACCESS_KEY": "access_key",
    "CLEARML_API_SECRET_KEY": "secret_key",
    "CLEARML_AUTH_TOKEN": "auth_token",
}


def _default_pools() -> list[PoolConfig]:
    """A beginner's pool: one queue, cheap tiers only, no expensive fallback."""
    return [PoolConfig(name="default", queues=["default"], tiers=["L4", "T4"])]


def _default_upgrade_from() -> list[str]:
    return ["T4"]


def _default_upgrade_to() -> list[str]:
    return ["L4"]


def _default_tier_tdp() -> dict[str, float]:
    return {"T4": 70.0, "L4": 72.0, "G4": 300.0, "A100": 400.0, "H100": 700.0}


def _default_tier_cu() -> dict[str, float]:
    return {
        "T4": 1.32,
        "L4": 2.73,
        "G4": 12.35,
        "A100": 12.0,
        "H100": 18.0,
        "V5E1": 3.43,
        "V6E1": 6.0,
    }


@dataclass
class ScalerConfig:
    """Runtime configuration. Worker-facing URLs are what Colab VMs dial."""

    api_server: str = "http://apiserver:8008"
    web_server: str = "http://webserver:8080"
    files_server: str = "http://fileserver:8081"
    worker_api_server: str = ""
    worker_web_server: str = ""
    worker_files_server: str = ""
    access_key: str = ""
    secret_key: str = ""
    auth_token: str = ""
    git_user: str = ""
    git_pass: str = ""
    extra_clearml_conf: str = ""
    extra_vm_bash_script: str = ""
    docker_image: str = ""
    tags: str = ""

    colab_bin: str = "colab"
    auth_mode: str = "adc"
    accounts: list[ColabAccountConfig] = field(default_factory=list)
    session_prefix: str = "cml-colab-"
    workers_prefix: str = "cml-colab"
    resource_name: str = "gpu"
    tpu_resource_name: str = "tpu"
    tier_limits: dict[str, int] = field(default_factory=dict)
    high_mem_tiers: list[str] = field(default_factory=list)
    max_account_gpu: int | None = None
    max_account_tpu: int | None = 1
    create_request_timeout_seconds: float = 300.0
    max_workers: int = 2

    pools: list[PoolConfig] = field(default_factory=_default_pools)
    high_priority_queues: list[str] = field(default_factory=list)
    preemptible_queues: list[str] = field(default_factory=list)
    preemptible_tag: str = "preemptible"
    enable_preemption: bool = False
    preemption_wait_seconds: float = 120.0

    free_worker_grace_seconds: float = 60.0
    min_queue_wait_seconds: float = 15.0
    worker_online_timeout_seconds: float = 120.0
    boot_grace_seconds: float = 300.0
    spin_up_cooldown_seconds: float = 30.0
    max_alloc_backoff_seconds: float = 120.0
    idle_timeout_minutes: float = 15.0
    enable_gpu_upgrade: bool = False
    orphan_recovery_mode: str = "clone_if_progress"
    async_spin_up: bool = True
    account_selection_policy: str = "highest_balance"
    orphan_cleanup_delay_seconds: float = 60.0
    ghost_worker_grace_seconds: float = 120.0
    max_orphan_recoveries: int = 3
    metrics_port: int = 0
    metrics_bind: str = "127.0.0.1"
    health_stale_seconds: float = 120.0
    webhook_url: str = ""
    webhook_format: str = "generic"
    webhook_cooldown_seconds: float = 1800.0
    webhook_timeout_seconds: float = 10.0
    monitor_forward_logs: bool = True
    upgrade_queue: str = "gpu-upgrade"
    upgrade_tag: str = "migratable"
    upgrade_from_tiers: list[str] = field(default_factory=_default_upgrade_from)
    upgrade_to_tiers: list[str] = field(default_factory=_default_upgrade_to)
    upgrade_probe_interval_seconds: float = 900.0
    upgrade_min_runtime_seconds: float = 120.0
    upgrade_stop_grace_seconds: float = 240.0
    upgrade_verify_seconds: float = 30.0
    max_worker_age_hours: float = 15.0
    poll_interval_seconds: float = 15.0

    enable_monitor: bool = True
    monitor_interval_seconds: float = 300.0
    monitor_project: str = "DevOps"
    monitor_task_name: str = "Colab Pool Monitor"
    min_cu_balance: float = 0.0
    tier_min_cu_balance: dict[str, float] = field(default_factory=dict)
    warm_idle_alert_minutes: float = 15.0
    underutil_gpu_pct: float = 40.0
    underutil_power_pct: float = 60.0
    underutil_alert_minutes: float = 15.0
    tier_tdp_watts: dict[str, float] = field(default_factory=_default_tier_tdp)
    tier_cu_per_hour: dict[str, float] = field(default_factory=_default_tier_cu)

    enable_data_prefetch: bool = False
    data_cache_root: str = "/content/clearml_data_cache"
    data_mount_root: str = "/data"
    data_min_free_gb: float = 25.0
    data_min_free_pct: float = 15.0
    data_max_cache_gb: float = 0.0
    data_download_connections: int = 16
    data_prefetch_poll_interval_seconds: float = 15.0
    data_prefetch_lookahead: int = 3
    data_prefetch_package_spec: str = "git+https://github.com/rxho/clearml-colab-autoscaler.git"
    data_install_aria2: bool = True
    data_local_map: dict[str, str] = field(default_factory=dict)
    data_local_search_dirs: list[str] = field(default_factory=list)

    keepalive_tick_seconds: float = 20.0
    keepalive_rotate_seconds: float = 90.0
    keepalive_exec_timeout_seconds: float = 140.0
    keepalive_os_timeout_seconds: float = 175.0
    keepalive_max_consecutive_misses: int = 2

    bootstrap_exec_timeout_seconds: float = 300.0
    bootstrap_os_timeout_seconds: float = 360.0

    state_dir: str = "/var/lib/clearml-colab-autoscaler"

    def resolved_accounts(self) -> list[ColabAccountConfig]:
        if not self.accounts:
            return [
                ColabAccountConfig(
                    name="default",
                    auth_mode=self.auth_mode,
                    tier_limits=dict(self.tier_limits),
                    max_gpu=self.max_account_gpu,
                    max_tpu=self.max_account_tpu,
                )
            ]
        enabled = [account for account in self.accounts if account.enabled]
        resolved: list[ColabAccountConfig] = []
        for account in enabled:
            config_path = account.config_path.strip()
            if not config_path and len(enabled) > 1 and account.credentials_file.strip():
                config_path = str(
                    Path(self.state_dir) / "accounts" / account.name / "sessions.json"
                )
            resolved.append(
                ColabAccountConfig(
                    name=account.name,
                    credentials_file=account.credentials_file.strip(),
                    config_path=config_path,
                    auth_mode=(account.auth_mode or self.auth_mode).strip().lower(),
                    tier_limits={
                        **self.tier_limits,
                        **{
                            str(key).strip().upper(): int(value)
                            for key, value in account.tier_limits.items()
                        },
                    },
                    max_gpu=(
                        self.max_account_gpu if account.max_gpu is None else int(account.max_gpu)
                    ),
                    max_tpu=(
                        self.max_account_tpu if account.max_tpu is None else int(account.max_tpu)
                    ),
                    priority=account.priority,
                    enabled=True,
                )
            )
        return resolved

    def validate(self) -> None:
        """Normalize and validate each configuration domain."""
        self._validate_accounts()
        self._validate_scheduler()
        self._validate_worker()
        self._validate_observability()
        # Pool validation runs last: it must see the normalized upgrade tiers.
        self._validate_pools()

    def _validate_accounts(self) -> None:
        """Validate account selection, identity, isolation, and account caps."""
        self.account_selection_policy = self.account_selection_policy.strip().lower()
        if self.account_selection_policy not in {"highest_balance", "priority", "round_robin"}:
            raise ConfigError(
                "account_selection_policy must be highest_balance, priority, or round_robin"
            )
        if self.accounts:
            names: set[str] = set()
            for account in self.accounts:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}", account.name):
                    raise ConfigError(f"invalid account name: {account.name!r}")
                if account.name in names:
                    raise ConfigError(f"duplicate account name: {account.name}")
                names.add(account.name)
                if account.auth_mode and account.auth_mode.strip().lower() not in {"adc", "oauth2"}:
                    raise ConfigError(f"account {account.name} auth_mode must be adc or oauth2")
                for label, value in (("max_gpu", account.max_gpu), ("max_tpu", account.max_tpu)):
                    if value is not None and value < 0:
                        raise ConfigError(f"account {account.name} {label} must be >= 0")
                self._normalize_tier_limits(
                    account.tier_limits, f"account {account.name} tier_limits"
                )
            resolved = self.resolved_accounts()
            if not resolved:
                raise ConfigError("at least one Colab account must be enabled")
            config_paths = [account.config_path for account in resolved]
            if len(config_paths) != len(set(config_paths)):
                raise ConfigError("enabled accounts must use unique config_path values")
            credentials = [
                account.credentials_file for account in resolved if account.credentials_file
            ]
            if len(credentials) != len(set(credentials)):
                raise ConfigError("enabled accounts must use unique credentials_file values")

    def _validate_scheduler(self) -> None:
        """Validate queue scheduling, recovery, cost floors, and upgrade policy."""
        if not self.session_prefix or ":" in self.session_prefix or "/" in self.session_prefix:
            raise ConfigError("session_prefix must be non-empty and must not contain ':' or '/'")
        if not self.workers_prefix or ":" in self.workers_prefix or "/" in self.workers_prefix:
            raise ConfigError("workers_prefix must be non-empty and must not contain ':' or '/'")
        if not self.resource_name or ":" in self.resource_name or "/" in self.resource_name:
            raise ConfigError("resource_name must be non-empty and must not contain ':' or '/'")
        if self.max_workers < 1:
            raise ConfigError("max_workers must be >= 1")
        if self.max_account_gpu is not None and self.max_account_gpu < 0:
            raise ConfigError("max_account_gpu must be >= 0")
        self.tier_limits = self._normalize_tier_limits(self.tier_limits, "tier_limits")
        if self.keepalive_max_consecutive_misses < 1:
            raise ConfigError("keepalive max_consecutive_misses must be >= 1")
        _require_positive(
            "poll_interval_seconds",
            self.poll_interval_seconds,
            "free_worker_grace_seconds",
            self.free_worker_grace_seconds,
            "min_queue_wait_seconds",
            self.min_queue_wait_seconds,
            "worker_online_timeout_seconds",
            self.worker_online_timeout_seconds,
            "boot_grace_seconds",
            self.boot_grace_seconds,
            "spin_up_cooldown_seconds",
            self.spin_up_cooldown_seconds,
            "max_alloc_backoff_seconds",
            self.max_alloc_backoff_seconds,
            "idle_timeout_minutes",
            self.idle_timeout_minutes,
            "max_worker_age_hours",
            self.max_worker_age_hours,
            "preemption_wait_seconds",
            self.preemption_wait_seconds,
            "monitor_interval_seconds",
            self.monitor_interval_seconds,
            "warm_idle_alert_minutes",
            self.warm_idle_alert_minutes,
            "underutil_alert_minutes",
            self.underutil_alert_minutes,
        )
        if self.min_cu_balance < 0:
            raise ConfigError("min_cu_balance must be >= 0")

        self.orphan_recovery_mode = str(self.orphan_recovery_mode).strip().lower()
        if self.orphan_recovery_mode not in {"clone_if_progress", "always_clone", "reset"}:
            raise ConfigError(
                "orphan_recovery_mode must be one of clone_if_progress, always_clone, reset"
            )

        self.tier_min_cu_balance = _normalize_rates(self.tier_min_cu_balance, "tier_min_cu_balance")

        self.upgrade_from_tiers = [tier.upper() for tier in self.upgrade_from_tiers]
        self.upgrade_to_tiers = [tier.upper() for tier in self.upgrade_to_tiers]
        _require_name("upgrade_queue", self.upgrade_queue)
        _require_name("upgrade_tag", self.upgrade_tag)
        for tier in self.upgrade_from_tiers + self.upgrade_to_tiers:
            _require_name("upgrade tier", tier)
        _require_positive(
            "upgrade_probe_interval_seconds",
            self.upgrade_probe_interval_seconds,
            "upgrade_min_runtime_seconds",
            self.upgrade_min_runtime_seconds,
            "upgrade_stop_grace_seconds",
            self.upgrade_stop_grace_seconds,
            "upgrade_verify_seconds",
            self.upgrade_verify_seconds,
        )

    def _validate_worker(self) -> None:
        """Validate worker runtimes, data prefetch, and timeout invariants."""
        if self.orphan_cleanup_delay_seconds < 0:
            raise ConfigError("orphan_cleanup_delay_seconds must be >= 0")
        if self.ghost_worker_grace_seconds < 0:
            raise ConfigError("ghost_worker_grace_seconds must be >= 0")
        if self.max_orphan_recoveries < 1:
            raise ConfigError("max_orphan_recoveries must be >= 1")
        if self.keepalive_max_consecutive_misses < 1:
            raise ConfigError("keepalive max_consecutive_misses must be >= 1")

        if self.data_min_free_gb < 0:
            raise ConfigError("data_min_free_gb must be >= 0")
        if not 0 <= self.data_min_free_pct < 100:
            raise ConfigError("data_min_free_pct must be in [0, 100)")
        if self.data_max_cache_gb < 0:
            raise ConfigError("data_max_cache_gb must be >= 0")
        if self.data_download_connections < 1:
            raise ConfigError("data_download_connections must be >= 1")
        if self.data_prefetch_poll_interval_seconds <= 0:
            raise ConfigError("data_prefetch_poll_interval_seconds must be > 0")
        if self.data_prefetch_lookahead < 1:
            raise ConfigError("data_prefetch_lookahead must be >= 1")
        _require_name("tpu_resource_name", self.tpu_resource_name)
        if self.max_account_tpu is not None and self.max_account_tpu < 0:
            raise ConfigError("max_account_tpu must be >= 0")
        if self.create_request_timeout_seconds <= 0:
            raise ConfigError("create_request_timeout_seconds must be > 0")

        try:
            validate_keepalive_timeouts(
                os_timeout=self.keepalive_os_timeout_seconds,
                exec_timeout=self.keepalive_exec_timeout_seconds,
                rotate_sec=self.keepalive_rotate_seconds,
                tick_sec=self.keepalive_tick_seconds,
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

        self.tier_tdp_watts = _normalize_rates(self.tier_tdp_watts, "tier_tdp_watts")
        self.tier_cu_per_hour = _normalize_rates(self.tier_cu_per_hour, "tier_cu_per_hour")

        if not (self.bootstrap_os_timeout_seconds > self.bootstrap_exec_timeout_seconds > 0):
            raise ConfigError(
                "bootstrap timeout invariant violated: "
                "os_timeout > exec_timeout > 0 "
                f"({self.bootstrap_os_timeout_seconds} > "
                f"{self.bootstrap_exec_timeout_seconds})"
            )

    def _validate_observability(self) -> None:
        """Validate monitor thresholds and HTTP alert delivery."""
        for label, pct in (
            ("underutil_gpu_pct", self.underutil_gpu_pct),
            ("underutil_power_pct", self.underutil_power_pct),
        ):
            pct = float(pct)
            if not 0 <= pct <= 100:
                raise ConfigError(f"{label} must be between 0 and 100")

        if not 0 <= self.metrics_port <= 65535:
            raise ConfigError("metrics_port must be between 0 and 65535")
        if self.health_stale_seconds <= 0:
            raise ConfigError("health_stale_seconds must be > 0")
        self.webhook_url = str(self.webhook_url).strip()
        if self.webhook_url and not self.webhook_url.startswith(("http://", "https://")):
            raise ConfigError("webhook_url must start with http:// or https://")
        self.webhook_format = str(self.webhook_format).strip().lower()
        if self.webhook_format not in WEBHOOK_FORMATS:
            raise ConfigError("webhook_format must be one of " + ", ".join(sorted(WEBHOOK_FORMATS)))
        if self.webhook_cooldown_seconds < 0:
            raise ConfigError("webhook_cooldown_seconds must be >= 0")
        if self.webhook_timeout_seconds <= 0:
            raise ConfigError("webhook_timeout_seconds must be > 0")

    @staticmethod
    def _normalize_tier_limits(raw: Mapping[str, Any], label: str) -> dict[str, int]:
        """Uppercase tier keys; every cap is a non-negative integer."""
        normalized: dict[str, int] = {}
        for key, value in dict(raw or {}).items():
            tier = str(key).strip().upper()
            _require_name("tier", tier)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"{label}[{tier}] must be an integer >= 0")
            normalized[tier] = value
        return normalized

    def _validate_pools(self) -> None:
        if not self.pools:
            raise ConfigError("pools must not be empty")
        owners: dict[str, str] = {}
        names: set[str] = set()
        for pool in self.pools:
            pool.name = pool.name.strip()
            _require_name("pool name", pool.name)
            if pool.name in names:
                raise ConfigError(f"duplicate pool name: {pool.name}")
            names.add(pool.name)
            pool.queues = [str(queue).strip() for queue in pool.queues]
            pool.extra_queues = [str(queue).strip() for queue in pool.extra_queues]
            if not pool.queues:
                raise ConfigError(f"pool {pool.name} must list at least one queue")
            for queue in [*pool.queues, *pool.extra_queues]:
                _require_name(f"pool {pool.name} queue", queue)
            if len(set(pool.queues)) != len(pool.queues):
                raise ConfigError(f"pool {pool.name} lists a queue twice")
            overlap = set(pool.queues) & set(pool.extra_queues)
            if overlap:
                raise ConfigError(
                    f"pool {pool.name} extra_queues must not repeat its own queues: "
                    f"{', '.join(sorted(overlap))}"
                )
            pool.tiers = [str(tier).strip().upper() for tier in pool.tiers]
            if not pool.tiers:
                raise ConfigError(f"pool {pool.name} must list at least one tier")
            for tier in pool.tiers:
                _require_name(f"pool {pool.name} tier", tier)
            if len(set(pool.tiers)) != len(pool.tiers):
                raise ConfigError(f"pool {pool.name} lists a tier twice")
            tpu_tiers = [tier for tier in pool.tiers if is_tpu_tier(tier)]
            if tpu_tiers and len(tpu_tiers) != len(pool.tiers):
                raise ConfigError(
                    f"pool {pool.name} mixes GPU and TPU tiers {pool.tiers}; "
                    "each pool must use a single accelerator family"
                )
            if pool.max_workers is not None and pool.max_workers < 1:
                raise ConfigError(f"pool {pool.name} max_workers must be >= 1")
            if pool.idle_timeout_minutes is not None and pool.idle_timeout_minutes < 0:
                raise ConfigError(f"pool {pool.name} idle_timeout_minutes must be >= 0")
            if pool.min_cu_balance is not None and pool.min_cu_balance < 0:
                raise ConfigError(f"pool {pool.name} min_cu_balance must be >= 0")
            for queue in pool.queues:
                if queue in owners:
                    raise ConfigError(
                        f"queue {queue} is owned by both pool {owners[queue]} and pool "
                        f"{pool.name}; list it in extra_queues of the second pool instead"
                    )
                owners[queue] = pool.name
        for pool in self.pools:
            # A worker of this pool must be able to run an extra queue's work.
            for queue in pool.extra_queues:
                owner = owners.get(queue)
                owner_pool = self.pool_by_name(owner) if owner else None
                if owner_pool is not None and owner_pool.is_tpu() != pool.is_tpu():
                    kind = "TPU" if pool.is_tpu() else "GPU"
                    raise ConfigError(
                        f"pool {pool.name} ({kind}) cannot list {queue} in extra_queues: "
                        f"pool {owner} serves the other accelerator family"
                    )
        for label, queues in (
            ("high_priority_queues", self.high_priority_queues),
            ("preemptible_queues", self.preemptible_queues),
        ):
            unknown = [queue for queue in queues if queue not in owners]
            if unknown:
                raise ConfigError(f"{label} names queue(s) no pool owns: {', '.join(unknown)}")
        upgrade_tiers = list(self.upgrade_from_tiers) + list(self.upgrade_to_tiers)
        if any(is_tpu_tier(tier) for tier in upgrade_tiers) and any(
            not is_tpu_tier(tier) for tier in upgrade_tiers
        ):
            raise ConfigError(
                "GPU upgrade paths cannot mix TPU and GPU tiers; "
                "cross-family upgrades are impossible"
            )

    def all_queues(self) -> list[str]:
        """Every queue in priority order: pool by pool, primary queues first."""
        return list(dict.fromkeys(queue for pool in self.pools for queue in pool.worker_queues()))

    def pool_for_queue(self, queue_name: str) -> PoolConfig | None:
        """The pool that owns ``queue_name``, or None for an unknown queue."""
        for pool in self.pools:
            if queue_name in pool.queues:
                return pool
        return None

    def pool_by_name(self, name: str) -> PoolConfig | None:
        for pool in self.pools:
            if pool.name == name:
                return pool
        return None

    def effective_idle_timeout_minutes(self, pool_name: str | None) -> float:
        pool = self.pool_by_name(pool_name) if pool_name else None
        if pool is not None and pool.idle_timeout_minutes is not None:
            return float(pool.idle_timeout_minutes)
        return float(self.idle_timeout_minutes)

    def is_keep_warm(self, pool_name: str | None) -> bool:
        return self.effective_idle_timeout_minutes(pool_name) <= 0

    def worker_queues_for_pool(self, pool: PoolConfig, tier: str) -> list[str]:
        """Queues a worker of ``tier`` in ``pool`` listens to, in order.

        An upgrade target also listens to the upgrade queue, ahead of its own,
        so the clone it serves is picked up before queued work.
        """
        queues = pool.worker_queues()
        targets = {item.upper() for item in self.upgrade_to_tiers}
        if self.enable_gpu_upgrade and tier.upper() in targets:
            return [self.upgrade_queue, *queues]
        return queues

    def effective_min_cu_balance(self, tier: str, pool: PoolConfig | None = None) -> float:
        """The floor for one tier in one pool: the strictest of the three."""
        pool_floor = (pool.min_cu_balance or 0.0) if pool is not None else 0.0
        return max(
            float(self.min_cu_balance),
            float(pool_floor),
            float(self.tier_min_cu_balance.get(str(tier).upper(), 0.0)),
        )

    @property
    def state_path(self) -> Path:
        return Path(self.state_dir) / "state.json"

    def worker_endpoints(self) -> tuple[str, str, str]:
        """URLs a Colab VM must use. Never fall back silently to a LAN-only host in logs."""
        return (
            self.worker_api_server or self.api_server,
            self.worker_web_server or self.web_server,
            self.worker_files_server or self.files_server,
        )


def _require_name(label: str, value: str) -> None:
    if not value or not str(value).strip() or ":" in value or "/" in value:
        raise ConfigError(f"{label} must be non-empty and must not contain ':' or '/'")


def _normalize_rates(raw: Mapping[str, Any], label: str) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for key, value in dict(raw or {}).items():
        name = str(key).strip().upper()
        _require_name("tier", name)
        rate = float(value)
        if rate < 0:
            raise ConfigError(f"{label}[{name}] must be >= 0")
        normalized[name] = rate
    return normalized


def _require_positive(name: str, value: float, *rest: Any) -> None:
    pairs = (name, value, *rest)
    if len(pairs) % 2:
        raise ConfigError("internal error: odd positive-check arguments")
    for index in range(0, len(pairs), 2):
        field_name = pairs[index]
        field_value = pairs[index + 1]
        if not isinstance(field_value, (int, float)) or field_value <= 0:
            raise ConfigError(f"{field_name} must be > 0")


def _flatten(raw: Mapping[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _SECTIONS:
            if not isinstance(value, Mapping):
                raise ConfigError(f"section {key!r} must be a mapping")
            for sub_key, sub_value in value.items():
                field_name = _SECTIONS[key].get(str(sub_key))
                if field_name is None:
                    raise ConfigError(f"unknown config key {key}.{sub_key}")
                flat[field_name] = sub_value
            continue
        if key in _FIELD_NAMES:
            flat[key] = value
            continue
        raise ConfigError(f"unknown config key {key!r}")
    return flat


def _field_types() -> dict[str, Any]:
    return {item.name: item.type for item in fields(ScalerConfig)}


def _coerce(field_name: str, value: Any) -> Any:
    annotation = _field_types()[field_name]
    text = str(annotation)
    if text.startswith("dict["):
        parsed = json.loads(value) if isinstance(value, str) else value
        if not isinstance(parsed, Mapping):
            raise ConfigError(f"{field_name} must be a mapping or JSON object")
        return dict(parsed)
    if field_name == "pools":
        return _parse_pools(value)
    if text == "int | None":
        if value is None or value == "":
            return None
        return int(value)
    if field_name == "accounts":
        try:
            entries = json.loads(value) if isinstance(value, str) else value
        except (TypeError, ValueError) as exc:
            raise ConfigError("accounts must be a list or JSON array") from exc
        if not isinstance(entries, (list, tuple)):
            raise ConfigError("accounts must be a list or JSON array")
        allowed = set(ColabAccountConfig.__dataclass_fields__)
        parsed_accounts: list[ColabAccountConfig] = []
        for entry in entries:
            if isinstance(entry, ColabAccountConfig):
                parsed_accounts.append(entry)
                continue
            if not isinstance(entry, Mapping):
                raise ConfigError("each account must be a mapping")
            unknown = set(entry) - allowed
            if unknown:
                raise ConfigError(f"unknown account keys: {', '.join(sorted(map(str, unknown)))}")
            values = dict(entry)
            for key in ("name", "credentials_file", "config_path", "auth_mode"):
                if key in values and not isinstance(values[key], str):
                    raise ConfigError(f"account {key} must be a string")
            if "name" not in values:
                raise ConfigError("account name is required")
            for key in ("max_gpu", "max_tpu", "priority"):
                if key in values and values[key] is not None:
                    item = values[key]
                    if isinstance(item, bool) or not isinstance(item, int):
                        raise ConfigError(f"account {key} must be an integer")
            if "enabled" in values and not isinstance(values["enabled"], bool):
                raise ConfigError("account enabled must be a boolean")
            parsed_accounts.append(ColabAccountConfig(**values))
        return parsed_accounts
    if text.startswith("list[") or annotation in {"list[str]", list[str]}:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if isinstance(value, (list, tuple)):
            return [str(part) for part in value]
        raise ConfigError(f"{field_name} must be a list or comma-separated string")
    if annotation == "bool" or annotation is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
            raise ConfigError(f"{field_name} must be a boolean, got {value!r}")
        return bool(value)
    if annotation == "int" or annotation is int:
        return int(value)
    if annotation == "float" or annotation is float:
        return float(value)
    if value is None:
        return ""
    return str(value)


def _parse_pools(value: Any) -> list[PoolConfig]:
    allowed = set(PoolConfig.__dataclass_fields__)
    try:
        entries = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError) as exc:
        raise ConfigError("pools must be a list or JSON array") from exc
    if not isinstance(entries, (list, tuple)):
        raise ConfigError("pools must be a list or JSON array")
    pools: list[PoolConfig] = []
    for entry in entries:
        if isinstance(entry, PoolConfig):
            pools.append(entry)
            continue
        if not isinstance(entry, Mapping):
            raise ConfigError("each pool must be a mapping")
        unknown = set(entry) - allowed
        if unknown:
            raise ConfigError(f"unknown pool keys: {', '.join(sorted(map(str, unknown)))}")
        pools.append(PoolConfig(**entry))
    return pools


def _apply_env(data: dict[str, Any], environ: Mapping[str, str]) -> None:
    for env_name, field_name in _CLEARML_ENV.items():
        if env_name in environ and environ[env_name] != "":
            data[field_name] = environ[env_name]
    for field_name in _FIELD_NAMES:
        env_name = f"COLAB_SCALER_{field_name.upper()}"
        if env_name in environ and environ[env_name] != "":
            data[field_name] = environ[env_name]


def config_from_mapping(
    raw: Mapping[str, Any],
    environ: Mapping[str, str] | None = None,
) -> ScalerConfig:
    data = _flatten(raw)
    if environ is not None:
        _apply_env(data, environ)
    coerced = {key: _coerce(key, value) for key, value in data.items()}
    config = ScalerConfig(**coerced)
    config.validate()
    # A webhook URL is a credential: it must never appear verbatim in a log.
    register_secrets(config.secret_key, config.git_pass, config.auth_token, config.webhook_url)
    return config


def load_config(
    path: str | Path,
    environ: Mapping[str, str] | None = None,
) -> ScalerConfig:
    """Load YAML, then apply ``COLAB_SCALER_*`` and standard ``CLEARML_*`` overrides."""
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError("config root must be a mapping")
    return config_from_mapping(raw, environ if environ is not None else os.environ)


def apply_clearml_env(config: ScalerConfig) -> None:
    """Point the ClearML SDK at the scaler's API, not at a developer's laptop conf.

    Worker VMs do not use these values. They receive ``worker_*`` URLs in their
    own ``clearml.conf``.
    """
    os.environ["CLEARML_API_HOST"] = config.api_server
    os.environ["CLEARML_WEB_HOST"] = config.web_server
    os.environ["CLEARML_FILES_HOST"] = config.files_server
    if config.access_key:
        os.environ["CLEARML_API_ACCESS_KEY"] = config.access_key
    if config.secret_key:
        os.environ["CLEARML_API_SECRET_KEY"] = config.secret_key
    if config.auth_token:
        os.environ["CLEARML_AUTH_TOKEN"] = config.auth_token
