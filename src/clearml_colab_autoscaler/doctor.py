"""``clearml-colab-autoscaler doctor`` and ``status``.

``doctor`` runs structured pre-flight checks and prints a PASS/WARN/FAIL
table; it never creates or stops anything. ``status`` prints a one-shot,
read-only view of accounts, sessions, workers, and queue backlog.

Every detail string passes through :func:`redact` before it is printed.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .colab_cli import ColabCLI, ColabError
from .config import ConfigError, ScalerConfig, load_config
from .monitor import _get, _unwrap_list
from .redact import redact

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
_LOW_BALANCE_CU = 50.0
_INTERNAL_HOSTNAMES = {"apiserver", "webserver", "fileserver", "localhost"}
_INTERNAL_SUFFIXES = (".local", ".internal", ".localhost", ".host.docker.internal")
_URL_LABELS = (
    ("worker_api_server", "api"),
    ("worker_web_server", "web"),
    ("worker_files_server", "files"),
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str
    hint: str = ""


# -- shared helpers ------------------------------------------------------


def _account_cli(config: ScalerConfig, account: Any) -> ColabCLI:
    return ColabCLI(
        colab_bin=config.colab_bin,
        auth_mode=account.auth_mode or config.auth_mode,
        account_name=account.name,
        credentials_file=account.credentials_file or None,
        config_path=account.config_path or None,
    )


def _looks_internal(host: str | None) -> bool:
    """True for loopback, private, or Docker-internal host names."""
    if not host:
        return False
    lowered = host.lower().rstrip(".")
    try:
        address = ipaddress.ip_address(lowered)
    except ValueError:
        address = None
    if address is not None:
        return address.is_private or address.is_loopback
    return (
        lowered in _INTERNAL_HOSTNAMES
        or lowered.endswith(_INTERNAL_SUFFIXES)
        or lowered.startswith(("apiserver", "webserver", "fileserver"))
    )


def _probe_url(url: str, timeout: float) -> tuple[str, str]:
    """Return ``(status, detail)`` for one ClearML endpoint probe."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            code = response.status
    except urllib.error.HTTPError as exc:
        # ClearML rejects unauthenticated GETs; any 4xx still proves the
        # service answered, a 5xx or a transport failure does not.
        code = exc.code
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return FAIL, f"{url}: unreachable ({redact(str(reason))})"
    if code >= 500:
        return FAIL, f"{url}: HTTP {code}"
    return PASS, f"{url}: HTTP {code} (reachable)"


def _error_text(exc: BaseException) -> str:
    return redact(f"{type(exc).__name__}: {exc}")


# -- doctor --------------------------------------------------------------


def _check_state_dir(config: ScalerConfig) -> CheckResult:
    state_dir = Path(config.state_dir)
    probe = state_dir / ".doctor-write-probe"
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return CheckResult(
            "state_dir",
            FAIL,
            f"{state_dir}: not writable ({_error_text(exc)})",
            "Mount a writable volume at the scaler's state_dir path.",
        )
    return CheckResult("state_dir", PASS, f"{state_dir} is writable")


def _check_colab_bin(config: ScalerConfig, timeout: float) -> CheckResult:
    binary = shutil.which(config.colab_bin)
    if binary is None:
        return CheckResult(
            "colab_bin",
            FAIL,
            f"'{config.colab_bin}' is not on PATH",
            "Install it inside the image or on the host: uv tool install google-colab-cli",
        )
    try:
        result = subprocess.run(
            [binary, "version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult(
            "colab_bin",
            FAIL,
            f"{binary}: cannot run ({_error_text(exc)})",
            "Reinstall google-colab-cli.",
        )
    version = " ".join((result.stdout or result.stderr).split())[:120]
    if result.returncode != 0:
        return CheckResult(
            "colab_bin",
            FAIL,
            f"{binary}: exit {result.returncode} {version}",
            "Reinstall google-colab-cli.",
        )
    return CheckResult("colab_bin", PASS, f"{binary}: {version or 'runnable'}")


def _target_queues(config: ScalerConfig) -> list[str]:
    targets = config.all_queues()
    if config.enable_gpu_upgrade and config.upgrade_queue:
        targets.append(config.upgrade_queue)
    return list(dict.fromkeys(targets))


def describe_pool(pool: Any) -> str:
    """One line per pool for the doctor table and the status view."""
    parts = [f"queues {','.join(pool.queues)}", f"tiers {','.join(pool.tiers)}"]
    if pool.extra_queues:
        parts.append(f"extra {','.join(pool.extra_queues)}")
    if pool.max_workers is not None:
        parts.append(f"max_workers {pool.max_workers}")
    timeout = "keep-warm" if pool.idle_timeout_minutes == 0 else pool.idle_timeout_minutes
    if timeout is not None:
        parts.append(f"idle {timeout} min")
    if pool.min_cu_balance is not None:
        parts.append(f"min {pool.min_cu_balance:g} CU")
    return "; ".join(parts)


def describe_limits(limits: Any) -> str:
    """Per-account concurrency limits in one short phrase."""
    parts = []
    if limits.max_gpu is not None:
        parts.append(f"max_gpu {limits.max_gpu}")
    if limits.max_tpu is not None:
        parts.append(f"max_tpu {limits.max_tpu}")
    if limits.tier_limits:
        parts.append(
            "tiers " + ",".join(f"{tier}={cap}" for tier, cap in sorted(limits.tier_limits.items()))
        )
    return ", ".join(parts) or "no concurrency caps"


def _check_pools(config: ScalerConfig) -> CheckResult:
    rendered = [f"{pool.name}: {describe_pool(pool)}" for pool in config.pools]
    return CheckResult("pools", PASS, " | ".join(rendered))


def _queue_names(api_client: Any) -> list[str]:
    response = api_client.queues.get_all()
    return [str(_get(queue, "name") or "") for queue in _unwrap_list(response, "queues")]


def _check_clearml_api(config: ScalerConfig) -> tuple[CheckResult, Any]:
    from .cli import make_api_client

    try:
        api_client = make_api_client(config)
        api_client.queues.get_all()
        api_client.workers.get_all()
    except Exception as exc:  # ClearML raises many client-side types
        return (
            CheckResult(
                "clearml_api",
                FAIL,
                f"cannot query ClearML ({_error_text(exc)})",
                "Check api_server and the access/secret key pair.",
            ),
            None,
        )
    return CheckResult("clearml_api", PASS, f"connected to {config.api_server}"), api_client


def _check_clearml_queues(config: ScalerConfig, api_client: Any) -> CheckResult:
    try:
        existing = set(_queue_names(api_client))
    except Exception as exc:
        return CheckResult("clearml_queues", FAIL, f"cannot list queues ({_error_text(exc)})")
    missing = [name for name in _target_queues(config) if name not in existing]
    if missing:
        return CheckResult(
            "clearml_queues",
            FAIL,
            f"missing queues: {', '.join(missing)}",
            "Run: clearml-colab-autoscaler init-queues --config <path>",
        )
    return CheckResult(
        "clearml_queues", PASS, f"all {len(_target_queues(config))} watched queue(s) exist"
    )


def _check_worker_urls(config: ScalerConfig, timeout: float) -> list[CheckResult]:
    results: list[CheckResult] = []
    urls = config.worker_endpoints()
    for (field, label), url in zip(_URL_LABELS, urls, strict=True):
        name = f"worker_{label}_url"
        if not getattr(config, field):
            results.append(
                CheckResult(
                    name,
                    WARN,
                    f"{field} is not set; Colab VMs would use {url}",
                    "Set the public worker_* URLs; Colab VMs cannot reach LAN hosts.",
                )
            )
            continue
        status, detail = _probe_url(url, timeout)
        hint = "Use the public URL ClearML workers can reach from the internet."
        if status is PASS and _looks_internal(urllib.parse.urlparse(url).hostname):
            status, hint = WARN, "Colab VMs cannot reach this host; use the public URL."
        results.append(CheckResult(name, status, detail, hint if status != PASS else ""))
    return results


def _check_account(config: ScalerConfig, account: Any, timeout: float) -> CheckResult:
    name = f"colab_account[{account.name}]"
    login_hint = (
        f"Run: clearml-colab-autoscaler auth login --out {account.credentials_file or '<path>'}"
    )
    if account.credentials_file and not os.access(account.credentials_file, os.R_OK):
        return CheckResult(
            name,
            FAIL,
            f"credentials file is not readable: {account.credentials_file}",
            login_hint,
        )
    cli = _account_cli(config, account)
    try:
        usage = cli.get_usage(timeout=timeout)
    except ColabError as exc:
        return CheckResult(name, FAIL, f"`colab usage` failed ({_error_text(exc)})", login_hint)
    try:
        sessions = cli.list_sessions(timeout=timeout)
    except ColabError as exc:
        return CheckResult(name, FAIL, f"`colab sessions` failed ({_error_text(exc)})", login_hint)
    managed = sum(1 for session in sessions if session.name.startswith(config.session_prefix))
    detail = (
        f"balance {usage.balance:.2f} CU, {usage.usage_rate:.2f} CU/hr, "
        f"{usage.active_assignments} active, {len(sessions)} listed "
        f"({managed} managed, {len(sessions) - managed} unmanaged); "
        f"{describe_limits(account)}"
    )
    if usage.balance < max(float(config.min_cu_balance), _LOW_BALANCE_CU):
        return CheckResult(
            name,
            WARN,
            detail,
            "Balance is low; top up compute units or raise min_cu_balance.",
        )
    return CheckResult(name, PASS, detail)


def run_doctor(config_path: str, timeout: float = 10.0) -> list[CheckResult]:
    """Run every pre-flight check in order; later checks need earlier ones."""
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        return [CheckResult("config", FAIL, redact(str(exc)), "Fix the YAML and try again.")]
    results = [CheckResult("config", PASS, f"loaded {config_path}")]
    results.append(_check_pools(config))
    results.append(_check_state_dir(config))
    results.append(_check_colab_bin(config, timeout))
    api_result, api_client = _check_clearml_api(config)
    results.append(api_result)
    if api_client is not None:
        results.append(_check_clearml_queues(config, api_client))
    results.extend(_check_worker_urls(config, timeout))
    for account in config.resolved_accounts():
        results.append(_check_account(config, account, timeout))
    return results


# -- status --------------------------------------------------------------


def _is_online(worker: Any, now: float, timeout_seconds: float) -> bool:
    raw = _get(worker, "last_report_time")
    if isinstance(raw, datetime):
        stamp = raw.timestamp()
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        stamp = float(raw)
        if stamp > 1e12:  # ClearML reports epoch milliseconds
            stamp /= 1000.0
    else:
        return False
    return 0 <= now - stamp <= timeout_seconds


def _task_name(api_client: Any, task_id: str) -> str:
    try:
        task = api_client.tasks.get_by_id(task=task_id)
        return str(_get(task, "name") or "")
    except Exception:
        return ""


def collect_status(config: ScalerConfig, timeout: float = 10.0) -> dict[str, Any]:
    """Read-only snapshot. Account and ClearML errors are reported per row."""
    now = datetime.now(timezone.utc).timestamp()
    accounts: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    pools: list[dict[str, Any]] = [
        {
            "name": pool.name,
            "queues": pool.queues,
            "extra_queues": pool.extra_queues,
            "tiers": pool.tiers,
            "max_workers": pool.max_workers,
            "idle_timeout_minutes": config.effective_idle_timeout_minutes(pool.name),
            "min_cu_balance": config.effective_min_cu_balance(pool.tiers[0], pool),
        }
        for pool in config.pools
    ]
    for account in config.resolved_accounts():
        row: dict[str, Any] = {
            "name": account.name,
            "enabled": True,
            "balance": None,
            "usage_rate": None,
            "active_assignments": None,
            "managed_sessions": 0,
            "unmanaged_sessions": 0,
            "limits": describe_limits(account),
            "error": None,
        }
        try:
            cli = _account_cli(config, account)
            usage = cli.get_usage(timeout=timeout)
            row.update(
                balance=round(usage.balance, 2),
                usage_rate=round(usage.usage_rate, 2),
                active_assignments=usage.active_assignments,
            )
            for session in cli.list_sessions(timeout=timeout):
                managed = session.name.startswith(config.session_prefix)
                row["managed_sessions" if managed else "unmanaged_sessions"] += 1
                sessions.append(
                    {
                        "name": session.name,
                        "account": account.name,
                        "tier": session.hardware.upper(),
                        "managed": managed,
                    }
                )
        except ColabError as exc:
            row["error"] = redact(str(exc))
        accounts.append(row)
    for account in config.accounts:
        if not account.enabled:
            accounts.append({"name": account.name, "enabled": False})

    workers: list[dict[str, Any]] = []
    queues: list[dict[str, Any]] = []
    try:
        from .cli import make_api_client

        api_client = make_api_client(config)
        for worker in _unwrap_list(api_client.workers.get_all(), "workers"):
            worker_id = str(_get(worker, "id") or "")
            task = _get(worker, "task")
            task_id = str(_get(task, "id") or "") if not isinstance(task, str) else task
            if not task_id:
                task_id = ""
            online = _is_online(worker, now, config.worker_online_timeout_seconds)
            workers.append(
                {
                    "id": worker_id,
                    "managed": worker_id.startswith(f"{config.workers_prefix}:"),
                    "state": ("BUSY" if task_id else "IDLE") if online else "OFFLINE",
                    "task_id": task_id,
                    "task_name": _task_name(api_client, task_id) if task_id else "",
                }
            )
        listed = _unwrap_list(api_client.queues.get_all(), "queues")
        by_name = {str(_get(queue, "name") or ""): queue for queue in listed}
        for name in _target_queues(config):
            queue = by_name.get(name)
            queues.append(
                {
                    "name": name,
                    "pending": len(_unwrap_list(queue, "entries")) if queue is not None else None,
                }
            )
    except Exception as exc:
        return {
            "accounts": accounts,
            "pools": pools,
            "sessions": sessions,
            "workers": workers,
            "queues": queues,
            "error": redact(str(exc)),
        }
    return {
        "accounts": accounts,
        "pools": pools,
        "sessions": sessions,
        "workers": workers,
        "queues": queues,
        "error": None,
    }


# -- rendering and commands ---------------------------------------------

_STATUS_ORDER = {FAIL: 0, WARN: 1, PASS: 2}


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(head) for head in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = ["  ".join(head.ljust(widths[index]) for index, head in enumerate(headers))]
    lines.append("  ".join("-" * width for width in widths))
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)))
    return "\n".join(lines)


def render_doctor(results: list[CheckResult]) -> str:
    rows = [
        [result.status, result.name, result.detail, result.hint]
        for result in sorted(results, key=lambda item: (_STATUS_ORDER[item.status], item.name))
    ]
    return _table(["STATUS", "CHECK", "DETAIL", "HINT"], rows)


def doctor_command(args: argparse.Namespace) -> int:
    results = run_doctor(args.config, args.timeout)
    if args.json:
        print(json.dumps([asdict(result) for result in results], indent=2))
    else:
        print(render_doctor(results))
    return 1 if any(result.status == FAIL for result in results) else 0


def _fmt(value: Any, pattern: str) -> str:
    return pattern.format(value) if value is not None else "-"


def render_status(snapshot: dict[str, Any]) -> str:
    sections = [
        _table(
            [
                "ACCOUNT",
                "ENABLED",
                "BALANCE (CU)",
                "USAGE (CU/HR)",
                "ACTIVE",
                "LIMITS",
                "ERROR",
            ],
            [
                [
                    row["name"],
                    "yes" if row["enabled"] else "no",
                    _fmt(row.get("balance"), "{:.2f}"),
                    _fmt(row.get("usage_rate"), "{:.2f}"),
                    _fmt(row.get("active_assignments"), "{}"),
                    row.get("limits") or "",
                    row.get("error") or "",
                ]
                for row in snapshot["accounts"]
            ],
        ),
        "Pools",
        _table(
            ["POOL", "QUEUES", "EXTRA", "TIERS", "MAX", "IDLE (MIN)", "MIN CU"],
            [
                [
                    row["name"],
                    ",".join(row["queues"]),
                    ",".join(row["extra_queues"]),
                    ",".join(row["tiers"]),
                    _fmt(row.get("max_workers"), "{}"),
                    _fmt(row.get("idle_timeout_minutes"), "{:g}"),
                    _fmt(row.get("min_cu_balance"), "{:g}"),
                ]
                for row in snapshot.get("pools") or []
            ],
        ),
        "Sessions (managed = created by this scaler)",
        _table(
            ["SESSION", "ACCOUNT", "TIER", "KIND"],
            [
                [
                    row["name"],
                    row["account"],
                    row["tier"],
                    "managed" if row["managed"] else "external",
                ]
                for row in snapshot["sessions"]
            ],
        ),
        "ClearML workers",
        _table(
            ["WORKER", "KIND", "STATE", "TASK"],
            [
                [
                    row["id"],
                    "managed" if row["managed"] else "external",
                    row["state"],
                    " ".join(part for part in (row["task_id"], row["task_name"]) if part),
                ]
                for row in snapshot["workers"]
            ],
        ),
        "Watched queues",
        _table(
            ["QUEUE", "PENDING"],
            [[row["name"], _fmt(row.get("pending"), "{}")] for row in snapshot["queues"]],
        ),
    ]
    backlog = [row["name"] for row in snapshot["queues"] if (row.get("pending") or 0) > 0]
    if backlog:
        sections.append(f"Backlog: {', '.join(backlog)}")
    if snapshot.get("error"):
        sections.append(f"ClearML error: {snapshot['error']}")
    return "\n\n".join(sections)


def status_command(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {redact(str(exc))}", file=sys.stderr)
        return 2
    snapshot = collect_status(config, args.timeout)
    if args.json:
        print(json.dumps(snapshot, indent=2))
    else:
        print(render_status(snapshot))
    return 1 if snapshot.get("error") else 0


# -- parsers -------------------------------------------------------------

TIMEOUT_HELP = "Timeout in seconds for each network probe"


def add_doctor_parser(subparsers: Any) -> None:
    doctor = subparsers.add_parser(
        "doctor",
        help="Run pre-flight checks (config, paths, Colab, ClearML, worker URLs)",
        description=(
            "Run pre-flight checks and print a PASS/WARN/FAIL table. "
            "Nothing is created, stopped, or modified."
        ),
    )
    doctor.add_argument("--config", required=True, help="Path to the YAML config file")
    doctor.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    doctor.add_argument("--timeout", type=float, default=10.0, help=TIMEOUT_HELP)


def add_status_parser(subparsers: Any) -> None:
    status = subparsers.add_parser(
        "status",
        help="Show a read-only view of accounts, sessions, workers, and queues",
        description="Print a one-shot read-only fleet view. Nothing is modified.",
    )
    status.add_argument("--config", required=True, help="Path to the YAML config file")
    status.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    status.add_argument("--timeout", type=float, default=10.0, help=TIMEOUT_HELP)
