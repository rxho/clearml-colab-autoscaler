"""Official ClearML ``CloudDriver`` for Colab GPU runtimes.

Safety invariants enforced here:

* Session names are colon-free so they fit ClearML's ``WorkerId`` regex.
* ``colab new`` is never wrapped in a short timeout, and assign retries are 0.
* Account-wide L4 usage, including unmanaged sibling sessions, is counted
  before an L4 allocation is attempted.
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
import shlex
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import attr
from clearml.automation.auto_scaler import WorkerId
from clearml.automation.cloud_driver import CloudDriver

from .colab_cli import (
    DEFAULT_CREATE_REQUEST_TIMEOUT,
    ColabAllocationError,
    ColabCLI,
    ColabSession,
    ColabTransientError,
    is_tpu_tier,
)
from .keepalive import KeepaliveManager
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


def render_clearml_conf(
    *,
    api_server: str,
    web_server: str,
    files_server: str,
    access_key: str,
    secret_key: str,
    git_user: str = "",
    git_pass: str = "",
    extra_clearml_conf: str = "",
) -> str:
    """HOCON conf written to ``/root/clearml.conf`` inside the Colab VM."""
    lines = [
        "api {",
        f"    api_server: {json.dumps(api_server)}",
        f"    web_server: {json.dumps(web_server)}",
        f"    files_server: {json.dumps(files_server)}",
        "    credentials {",
        f"        access_key: {json.dumps(access_key)}",
        f"        secret_key: {json.dumps(secret_key)}",
        "    }",
        "}",
        "agent {",
    ]
    if git_user:
        lines.append(f"    git_user: {json.dumps(git_user)}")
    if git_pass:
        lines.append(f"    git_pass: {json.dumps(git_pass)}")
    lines.extend(
        [
            "}",
            "agent.package_manager.system_site_packages: true",
        ]
    )
    if extra_clearml_conf.strip():
        lines.append(extra_clearml_conf.rstrip())
    return "\n".join(lines) + "\n"


def render_bootstrap_script(
    *,
    conf_text: str,
    extra_bash: str,
    launch_bash: str,
    metadata: dict[str, Any],
    prefetch: dict[str, Any] | None = None,
) -> str:
    """Python file executed by ``colab exec -f``. The kernel is not a shell."""
    payload: dict[str, Any] = {
        "conf": conf_text,
        "extra_bash": extra_bash,
        "launch": launch_bash,
        "meta": metadata,
    }
    if prefetch:
        payload["prefetch"] = prefetch
    header = (
        "import json\n"
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        f"PAYLOAD = json.loads({json.dumps(payload)!r})\n"
        "os.makedirs('/root', exist_ok=True)\n"
        "os.makedirs('/content', exist_ok=True)\n"
        "with open('/root/clearml.conf', 'w', encoding='utf-8') as handle:\n"
        "    handle.write(PAYLOAD['conf'])\n"
        "os.chmod('/root/clearml.conf', 0o600)\n"
        "with open('/content/colab_scaler_meta.json', 'w', encoding='utf-8') as handle:\n"
        "    json.dump(PAYLOAD['meta'], handle)\n"
        "if subprocess.call([sys.executable, '-c', 'import clearml_agent']) != 0:\n"
        "    subprocess.check_call([\n"
        "        sys.executable, '-m', 'pip', 'install', '-q',\n"
        "        '--disable-pip-version-check', 'clearml-agent',\n"
        "    ])\n"
    )
    prefetch_setup = ""
    prefetch_launch = ""
    if prefetch:
        prefetch_setup = (
            "if subprocess.call([sys.executable, '-c', 'import clearml_colab_autoscaler']) != 0:\n"
            "    if subprocess.call([\n"
            "        sys.executable, '-m', 'pip', 'install', '-q',\n"
            "        '--disable-pip-version-check', PAYLOAD['prefetch']['package_spec'],\n"
            "    ]) != 0:\n"
            "        print('warning: prefetch package install failed; prefetch disabled',\n"
            "              flush=True)\n"
            "if PAYLOAD['prefetch'].get('install_aria2'):\n"
            "    subprocess.call(['bash', '-lc',\n"
            "        'command -v aria2c >/dev/null 2>&1 || '\n"
            "        '(apt-get update -qq && apt-get install -y -qq aria2)'])\n"
        )
        prefetch_launch = (
            "# Companion daemon: a failure here must never fail the bootstrap.\n"
            "subprocess.call(['bash', '-lc', PAYLOAD['prefetch']['launch']])\n"
        )
    footer = (
        "extra = PAYLOAD['extra_bash'].strip()\n"
        "if extra:\n"
        "    subprocess.check_call(['bash', '-lc', extra])\n"
        + prefetch_launch
        + "subprocess.check_call(['bash', '-lc', PAYLOAD['launch']])\n"
    )
    return header + prefetch_setup + footer


def _daemon_launch(
    worker_id: str,
    session_name: str,
    queues: list[str],
    data_env: dict[str, str] | None = None,
    *,
    cpu_only: bool = False,
    extra_env: dict[str, str] | None = None,
) -> str:
    """Launch the agent. ``--config-file`` is a top-level clearml-agent flag.

    Putting it after ``daemon`` makes clearml-agent  exit 2 with
    ``unrecognized arguments: --config-file``. A one-second ``kill -0`` check
    turns an immediate crash into a bootstrap failure so the VM is stopped.
    TPU runtimes launch ``--cpu-only`` (no CUDA device on the VM) with
    ``PJRT_DEVICE=TPU`` exported.
    """
    quoted_queues = " ".join(shlex.quote(queue) for queue in queues)
    quoted_worker = shlex.quote(worker_id)
    quoted_session = shlex.quote(session_name)
    env_bits = [
        f"CLEARML_WORKER_ID={quoted_worker}",
        f"COLAB_SESSION_NAME={quoted_session}",
    ]
    for key, value in sorted((data_env or {}).items()):
        env_bits.append(f"{key}={shlex.quote(value)}")
    for key, value in sorted((extra_env or {}).items()):
        env_bits.append(f"{key}={shlex.quote(value)}")
    cpu_only_flag = "--cpu-only " if cpu_only else ""
    return (
        "nohup env "
        + " ".join(env_bits)
        + " "
        "clearml-agent --config-file /root/clearml.conf daemon "
        f"--queue {quoted_queues} "
        + cpu_only_flag
        + "--foreground "
        "> /content/clearml_agent.log 2>&1 & "
        'pid=$!; echo "$pid" > /content/clearml_agent.pid; '
        "sleep 1; "
        'if ! kill -0 "$pid" 2>/dev/null; then '
        "echo 'clearml-agent exited immediately'; "
        "tail -n 80 /content/clearml_agent.log; "
        "exit 1; "
        "fi"
    )


def _prefetch_daemon_launch(
    queues: list[str],
    *,
    cache_root: str,
    mount_root: str,
    min_free_gb: float,
    min_free_pct: float,
    max_cache_gb: float,
    connections: int,
    poll_interval: float,
    lookahead: int,
    use_aria2: bool,
    data_env: dict[str, str],
    worker_id: str = "",
) -> str:
    """Non-fatal companion prefetch daemon launched beside the agent."""
    quoted_queues = " ".join(shlex.quote(queue) for queue in queues)
    env_values = {"CLEARML_WORKER_ID": worker_id, **data_env}
    env_prefix = " ".join(
        f"{key}={shlex.quote(str(value))}" for key, value in env_values.items()
    )
    flags = [
        "--config-file /root/clearml.conf",
        f"--worker-id {shlex.quote(worker_id)}",
        f"--queues {quoted_queues}",
        f"--cache-root {shlex.quote(cache_root)}",
        f"--mount-root {shlex.quote(mount_root)}",
        f"--min-free-gb {min_free_gb}",
        f"--min-free-pct {min_free_pct}",
        f"--max-cache-gb {max_cache_gb}",
        f"--connections {connections}",
        f"--poll-interval {poll_interval}",
        f"--lookahead {lookahead}",
    ]
    if not use_aria2:
        flags.append("--no-aria2")
    return (
        f"nohup nice -n 15 env {env_prefix} clearml-colab-prefetch {' '.join(flags)} "
        "> /content/clearml_prefetch.log 2>&1 & "
        'pid=$!; echo "$pid" > /content/clearml_prefetch.pid; '
        'if ! kill -0 "$pid" 2>/dev/null; then '
        "echo 'clearml-colab-prefetch failed to start'; "
        "tail -n 40 /content/clearml_prefetch.log; "
        "fi"
    )


def _is_allocation_failure(exc: BaseException) -> bool:
    if isinstance(exc, ColabAllocationError):
        return True
    text = str(exc)
    return any(marker in text for marker in _ALLOCATION_MARKERS)


def _count_l4(sessions: list[ColabSession]) -> int:
    return sum(1 for session in sessions if session.hardware.strip().upper() == "L4")


def _count_tpu(sessions: list[ColabSession]) -> int:
    return sum(1 for session in sessions if session.is_tpu)


@dataclass(frozen=True)
class _OrphanWatch:
    session_name: str
    tier: str
    before_endpoints: frozenset[str]
    expires_at: float


@attr.s
class ColabDriver(CloudDriver):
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
    tier_fallback = attr.ib(factory=lambda: ["L4", "G4", "T4"])
    tier_queues = attr.ib(factory=dict)
    high_mem_tiers = attr.ib(factory=list)
    max_account_l4 = attr.ib(default=2)
    max_account_tpu = attr.ib(default=1)
    create_request_timeout_seconds = attr.ib(default=DEFAULT_CREATE_REQUEST_TIMEOUT)
    orphan_cleanup_delay_seconds = attr.ib(default=60.0)
    clock = attr.ib(default=None)
    queue_tier_fallback = attr.ib(factory=dict)
    queues = attr.ib(factory=lambda: ["colab-p0", "colab-p1", "colab-p2"])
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
    data_local_map = attr.ib(factory=dict)
    data_local_search_dirs = attr.ib(factory=list)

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
        self.last_stop_verified = False
        register_secrets(self.secret_key, self.git_pass, self.auth_token)
        if self.cli is None:
            self.cli = ColabCLI(
                colab_bin=self.colab_bin,
                auth_mode=self.auth_mode,
                create_request_timeout=self.create_request_timeout_seconds,
            )
        if self.keepalive_manager is None:
            self.keepalive_manager = KeepaliveManager(
                self.cli,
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
    def logger(self) -> logging.Logger:  # type: ignore[override]
        scaler = getattr(self, "scaler", None)
        scaler_logger = getattr(scaler, "logger", None) if scaler is not None else None
        if scaler_logger is not None:
            return scaler_logger
        return logger

    def spin_up_worker(
        self,
        resource: dict,
        worker_prefix: str,
        queue_name: str,
        task_id: str,
    ) -> str | None:
        tiers = self.resolve_tiers(resource)
        try:
            sessions = self.cli.list_sessions()
        except ColabTransientError:
            self.logger.error(
                "refusing to allocate: colab sessions failed, L4 cap is unknown"
            )
            raise
        before_endpoints = {session.endpoint_id for session in sessions if session.endpoint_id}
        active_l4 = _count_l4(sessions)
        active_tpu = _count_tpu(sessions)
        existing = {session.name for session in sessions}
        configured_high_mem = resource.get("high_mem_tiers") or self.high_mem_tiers
        high_mem_tiers = {tier.upper() for tier in configured_high_mem}
        cap = int(resource.get("max_account_l4", self.max_account_l4))
        tpu_cap = int(resource.get("max_account_tpu", self.max_account_tpu))

        for tier in tiers:
            if tier.upper() == "L4" and active_l4 >= cap:
                self.logger.info(
                    "skipping L4: active L4 sessions %s >= max_account_l4 %s",
                    active_l4,
                    cap,
                )
                continue
            if is_tpu_tier(tier) and active_tpu >= tpu_cap:
                self.logger.info(
                    "skipping %s: active TPU sessions %s >= max_account_tpu %s",
                    tier,
                    active_tpu,
                    tpu_cap,
                )
                continue
            session_name = self.make_session_name(tier, existing)
            worker_id = self.build_worker_id(worker_prefix, tier, session_name, resource)
            high_mem = (not is_tpu_tier(tier)) and (tier.upper() in high_mem_tiers)
            try:
                self.cli.create_session(session_name, tier, high_mem=high_mem)
            except ColabTransientError:
                cleaned = self._cleanup_post_create_orphan(
                    session_name=session_name, tier=tier, before_endpoints=before_endpoints
                )
                self._watch_delayed_orphan(session_name, tier, before_endpoints, cleaned)
                raise
            except Exception as exc:
                cleaned = self._cleanup_post_create_orphan(
                    session_name=session_name, tier=tier, before_endpoints=before_endpoints
                )
                self._watch_delayed_orphan(session_name, tier, before_endpoints, cleaned)
                if _is_allocation_failure(exc):
                    self.logger.info(
                        "allocation failed for tier %s (%s); trying next tier",
                        tier,
                        redact(str(exc)),
                    )
                    continue
                self.logger.error(
                    "colab new failed for tier %s: %s",
                    tier,
                    redact(str(exc)),
                )
                return None
            queues = self.resolve_queues_for_tier(resource, tier, queue_name)
            try:
                self._bootstrap(
                    session_name=session_name,
                    worker_id=worker_id,
                    tier=tier,
                    queues=queues,
                    task_id=task_id or "",
                )
            except Exception as exc:
                self.logger.error(
                    "bootstrap failed for %s: %s",
                    session_name,
                    redact(str(exc)),
                )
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
                return None
            self.keepalive_manager.start(session_name)
            created_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            meta = {
                "session_name": session_name,
                "worker_id": worker_id,
                "tier": tier,
                "accelerator_type": "tpu" if is_tpu_tier(tier) else "gpu",
                "created_at_utc": created_at_utc,
                "queues": list(queues),
                "task_id": task_id or "",
            }
            with self._meta_lock:
                self.last_metadata = dict(meta)
                self._metadata_by_session[session_name] = dict(meta)
            self.logger.info(
                "allocated %s tier %s worker %s",
                session_name,
                tier,
                worker_id,
            )
            return session_name
        self.logger.error("all accelerator tiers failed allocation: %s", ", ".join(tiers))
        return None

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
        try:
            self.cli.stop_session(instance_id)
        except Exception as exc:
            self.logger.error("colab stop failed for %s: %s", instance_id, redact(str(exc)))
        self._verify_stopped(instance_id)

    def resolve_tiers(self, resource: dict | None) -> list[str]:
        resource = resource or {}
        if resource.get("tier_fallback"):
            return [str(tier) for tier in resource["tier_fallback"]]
        if resource.get("gpu_tier"):
            return [str(resource["gpu_tier"])]
        return [str(tier) for tier in self.tier_fallback]

    def _watch_delayed_orphan(
        self,
        session_name: str,
        tier: str,
        before_endpoints: set[str],
        cleaned: list[str],
    ) -> None:
        if cleaned or self.orphan_cleanup_delay_seconds <= 0:
            return
        watch = _OrphanWatch(
            session_name=session_name,
            tier=tier.strip().upper(),
            before_endpoints=frozenset(before_endpoints),
            expires_at=self._clock() + self.orphan_cleanup_delay_seconds,
        )
        with self._meta_lock:
            self._pending_orphan_watches.append(watch)

    def reap_delayed_orphans(
        self,
        sessions: list[ColabSession],
        now: float,
        *,
        inflight_tiers: set[str] | None = None,
    ) -> list[str]:
        busy_tiers = {tier.strip().upper() for tier in (inflight_tiers or set()) if tier}
        with self._meta_lock:
            watches = [
                watch for watch in self._pending_orphan_watches if watch.expires_at >= now
            ]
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
                and (session.name == watch.session_name or session.name.strip() == "?")
            ]
            if not matches:
                remaining.append(watch)
                continue
            failed = False
            watch_cleaned = False
            for session in matches:
                try:
                    if session.name == watch.session_name:
                        self.cli.stop_session(session.name)
                        self.logger.warning(
                            "ORPHAN_CLEANUP delayed stopped late-arriving named orphan %s (%s)",
                            session.name,
                            session.endpoint_id,
                        )
                    else:
                        self.cli.unassign_endpoint(session.endpoint_id)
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
        self, *, session_name: str, tier: str, before_endpoints: set[str]
    ) -> list[str]:
        try:
            after = self.cli.list_sessions()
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
                    self.cli.stop_session(session_name)
                    self.logger.warning(
                        "ORPHAN_CLEANUP stopped post-create named orphan %s (%s)",
                        session_name,
                        endpoint_id,
                    )
                else:
                    self.cli.unassign_endpoint(endpoint_id)
                    self.logger.warning(
                        "ORPHAN_CLEANUP unassigned post-create unnamed [?] orphan "
                        "endpoint %s tier=%s",
                        endpoint_id,
                        want_tier,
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
        """Choose daemon queues only after the assigned tier is known."""
        resource = resource or {}
        mapping = resource.get("tier_queues")
        if mapping is None:
            mapping = self.tier_queues or {}
        normalized = {
            str(key).upper(): [str(item) for item in value] for key, value in mapping.items()
        }
        selected = normalized.get(str(tier).upper())
        if selected:
            return selected
        queues = self.resolve_queues(resource, queue_name)
        qtf = resource.get("queue_tier_fallback") or self.queue_tier_fallback or {}
        if not qtf:
            return queues
        tpu_tier = is_tpu_tier(tier)

        def same_family(queue: str) -> bool:
            # Never infer another queue's family from resource["tier_fallback"]:
            # that list describes the tier currently being provisioned (e.g.
            # ["V5E1"]), so falling back to it would let a GPU queue pass the
            # family check on a TPU worker. The global default is the only safe
            # fallback for queues the user did not declare explicitly.
            tiers = qtf.get(queue) or self.tier_fallback
            if not tiers:
                return True
            return any(is_tpu_tier(t) for t in tiers) == tpu_tier

        filtered = [queue for queue in queues if same_family(queue)]
        if queue_name and queue_name not in filtered and same_family(queue_name):
            filtered.append(queue_name)
        if not filtered:
            # Nothing matched the family; keep just the requested queue rather
            # than leaking the other accelerator's queues onto this worker.
            return [queue_name] if queue_name else queues
        return filtered

    def resolve_queues(self, resource: dict | None, queue_name: str) -> list[str]:
        resource = resource or {}
        if resource.get("queues"):
            return [str(queue) for queue in resource["queues"]]
        queues = [str(queue) for queue in self.queues]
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
    ) -> None:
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
            self.cli.exec_file(
                session_name,
                path,
                exec_timeout=self.bootstrap_exec_timeout,
                os_timeout=self.bootstrap_os_timeout,
            )
        finally:
            if path is not None:
                Path(path).unlink(missing_ok=True)

    def _verify_stopped(self, instance_id: str) -> None:
        """Set ``last_stop_verified`` only when a successful listing omits the id."""
        self.last_stop_verified = False
        try:
            sessions = self.cli.list_sessions()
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
            self.cli.stop_session(instance_id)
        except Exception as exc:
            self.logger.error(
                "colab stop retry failed for %s: %s",
                instance_id,
                redact(str(exc)),
            )
        try:
            sessions = self.cli.list_sessions()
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
            tier_fallback=list(config.tier_fallback),
            tier_queues=dict(config.tier_queues),
            high_mem_tiers=list(config.high_mem_tiers),
            max_account_l4=config.max_account_l4,
            queues=list(config.queues),
            bootstrap_exec_timeout=config.bootstrap_exec_timeout_seconds,
            bootstrap_os_timeout=config.bootstrap_os_timeout_seconds,
            keepalive_tick_seconds=config.keepalive_tick_seconds,
            keepalive_rotate_seconds=config.keepalive_rotate_seconds,
            keepalive_exec_timeout_seconds=config.keepalive_exec_timeout_seconds,
            keepalive_os_timeout_seconds=config.keepalive_os_timeout_seconds,
            tpu_resource_name=str(getattr(config, "tpu_resource_name", "tpu")),
            max_account_tpu=int(getattr(config, "max_account_tpu", 1)),
            create_request_timeout_seconds=float(
                getattr(config, "create_request_timeout_seconds", 300.0)
            ),
            orphan_cleanup_delay_seconds=float(
                getattr(config, "orphan_cleanup_delay_seconds", 60.0)
            ),
            queue_tier_fallback=dict(getattr(config, "queue_tier_fallback", {}) or {}),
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
            "tier_fallback",
            "high_mem_tiers",
            "max_account_l4",
            "max_account_tpu",
            "create_request_timeout_seconds",
            "orphan_cleanup_delay_seconds",
            "queue_tier_fallback",
            "queues",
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
