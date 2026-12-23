"""Generate ``docs/reference/configuration.md`` from ``config.py``.

Run ``uv run python scripts/gen_config_docs.py`` after adding or renaming a
config field. Types and defaults come from the dataclass, so the reference
cannot drift; only the one-line descriptions live here.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

from clearml_colab_autoscaler import config as config_module

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "reference" / "configuration.md"

DESCRIPTIONS: dict[str, str] = {
    "clearml.api_server": "ClearML API host the scaler dials (LAN address).",
    "clearml.web_server": "ClearML web host the scaler dials.",
    "clearml.files_server": "ClearML files host the scaler dials.",
    "clearml.worker_api_server": "Public API host handed to Colab VMs; falls back to `api_server`.",
    "clearml.worker_web_server": "Public web host handed to Colab VMs; falls back to `web_server`.",
    "clearml.worker_files_server": "Public files host for Colab VMs; falls back to `files_server`.",
    "clearml.access_key": "ClearML API access key. Prefer the env override.",
    "clearml.secret_key": "ClearML API secret key. Prefer the env override.",
    "clearml.auth_token": "ClearML auth token, used instead of access/secret when set.",
    "clearml.git_user": "Git username written into the VM's `clearml.conf`.",
    "clearml.git_pass": "Git password written into the VM's `clearml.conf`.",
    "clearml.extra_clearml_conf": "Verbatim text appended to the VM's `/root/clearml.conf`.",
    "clearml.workers_prefix": "Prefix of the ClearML worker ids the scaler owns.",
    "clearml.docker_image": "Docker image passed to `clearml-agent`; empty uses the agent default.",
    "clearml.tags": "Comma-separated task tags the Colab agents accept.",
    "colab.bin": "`google-colab-cli` executable.",
    "colab.auth_mode": "Auth mode passed as `colab --auth=<mode>`.",
    "colab.accounts": "Optional account list; omit for single-account behavior.",
    "colab.session_prefix": "Session name prefix. `spin_down` refuses anything else.",
    "colab.resource_name": "Worker-id resource label for GPU tiers.",
    "colab.tpu_resource_name": "Worker-id resource label for TPU tiers.",
    "colab.tier_fallback": "GPU tiers tried in order for a queue with no `queue_tier_fallback`.",
    "colab.high_mem_tiers": "GPU tiers requested with `--high-mem`. TPU tiers never take it.",
    "colab.max_account_l4": "Per-account cap on every active L4 session, including unmanaged ones.",
    "colab.max_account_tpu": "Per-account cap on every active TPU session.",
    "colab.create_request_timeout_seconds": "`COLAB_CLI_REQUEST_TIMEOUT` for `colab new`.",
    "colab.extra_vm_bash_script": "Extra bash appended to the bootstrap script.",
    "scaler.queues": "Watched queues in priority order.",
    "scaler.max_workers": "Cap on managed plus booting sessions; external workers do not count.",
    "scaler.high_priority_queues": "Queues that never have their tasks preempted.",
    "scaler.preemptible_queues": "Queues whose tagged tasks may be preempted.",
    "scaler.preemptible_tag": "Task tag that marks a task preemptible.",
    "scaler.enable_preemption": "Enable preemption. Off by default; needs the tag too.",
    "scaler.preemption_wait_seconds": "How long a preempted task may finish before it is reset.",
    "scaler.free_worker_grace_seconds": "Wait for an idle external worker before paying for a VM.",
    "scaler.min_queue_wait_seconds": "Minimum queue wait before a new VM is created.",
    "scaler.worker_online_timeout_seconds": "Online while the last report is younger than this.",
    "scaler.boot_grace_seconds": "Time a booting session may take before it is considered failed.",
    "scaler.spin_up_cooldown_seconds": "Minimum time between two spin-ups of one lane.",
    "scaler.max_alloc_backoff_seconds": "Backoff after a failed allocation; other lanes still run.",
    "scaler.idle_timeout_minutes": "Idle time before an idle managed worker is stopped.",
    "scaler.queue_tier_fallback": "Per queue: the tiers it may request. Default: `tier_fallback`.",
    "scaler.tier_queues": "Per tier: the queues its workers listen to, chosen after assignment.",
    "scaler.tier_idle_timeout_minutes": "Per tier idle time; `0` keeps the tier warm.",
    "scaler.enable_gpu_upgrade": "Enable the acquire-first live GPU upgrade.",
    "scaler.upgrade_queue": "Queue the upgraded clone is enqueued on.",
    "scaler.upgrade_tag": "Task tag that makes a running task eligible for an upgrade.",
    "scaler.upgrade_from_tiers": "Tiers a task is upgraded from.",
    "scaler.upgrade_to_tiers": "Tiers a task is upgraded to.",
    "scaler.upgrade_probe_interval_seconds": "Time between upgrade probes.",
    "scaler.upgrade_min_runtime_seconds": "Minimum runtime before a task is probed.",
    "scaler.upgrade_stop_grace_seconds": "Wait for the source to stop and release its worker.",
    "scaler.upgrade_verify_seconds": "Wait for the clone to start iterating before release.",
    "scaler.max_worker_age_hours": "Drain age for managed workers; stopped once idle.",
    "scaler.poll_interval_seconds": "Seconds between reconcile ticks.",
    "scaler.enable_monitor": "Enable the ClearML pool monitor task.",
    "scaler.monitor_interval_seconds": "Seconds between monitor reports.",
    "scaler.monitor_project": "ClearML project of the monitor task.",
    "scaler.monitor_task_name": "Name of the monitor task.",
    "scaler.min_cu_balance": "No new VM below this total balance. `0` disables the fuse.",
    "scaler.high_tier_min_cu_balance": "No G4/A100/H100 below this balance; L4/T4 keep serving.",
    "scaler.warm_idle_alert_minutes": "Alert when a warm GPU is idle this long with work queued.",
    "scaler.underutil_gpu_pct": "`GPU_UNDERUTILIZED` threshold on utilization.",
    "scaler.underutil_power_pct": "`GPU_UNDERUTILIZED` threshold on power as % of TDP.",
    "scaler.underutil_alert_minutes": "Minimum time under both thresholds before alerting.",
    "scaler.tier_tdp_watts": "TDP per GPU tier, for the power-as-%-of-TDP series.",
    "scaler.tier_cu_per_hour": "Compute units per hour per tier, for burn estimates.",
    "scaler.orphan_recovery_mode": "`clone_if_progress`, `always_clone`, or `reset`.",
    "scaler.async_spin_up": "Per-lane spin-ups in background threads; `--once` stays synchronous.",
    "scaler.account_selection_policy": "`highest_balance`, `priority`, or `round_robin`.",
    "scaler.orphan_cleanup_delay_seconds": "How long a `[?]` endpoint is watched after a timeout.",
    "scaler.ghost_worker_grace_seconds": "Grace before a lost worker's task is recovered.",
    "scaler.max_orphan_recoveries": "Recoveries per lineage before `ORPHAN_RECOVERY_CAP_REACHED`.",
    "scaler.metrics_port": "HTTP port for `/healthz` and `/metrics`. `0` disables the server.",
    "scaler.metrics_bind": "Address the HTTP server binds.",
    "scaler.health_stale_seconds": "A tick older than this makes `/healthz` answer 503.",
    "scaler.webhook_url": "Webhook to send alerts to. A credential: redacted from every log line.",
    "scaler.webhook_format": "`generic`, `slack`, `discord`, or `feishu`.",
    "scaler.webhook_cooldown_seconds": "Minimum time between two alerts on one event and subject.",
    "scaler.webhook_timeout_seconds": "HTTP timeout for one webhook delivery.",
    "scaler.monitor_forward_logs": "Forward redacted warnings and events to the monitor console.",
    "scaler.state_dir": "Directory for `state.json` and per-account CLI session stores.",
    "data_cache.enable_prefetch": "Start `clearml-colab-prefetch` on each VM.",
    "data_cache.cache_root": "Download cache root on the worker (`CLEARML_DATA_CACHE_ROOT`).",
    "data_cache.mount_root": "Where datasets are mounted (`CLEARML_DATA_MOUNT_ROOT`).",
    "data_cache.min_free_gb": "Disk waterline in GiB; downloads stop below it.",
    "data_cache.min_free_pct": "Disk waterline as a percentage.",
    "data_cache.max_cache_gb": "Cache size cap for eviction; `0` is unlimited.",
    "data_cache.connections": "Parallel connections per download.",
    "data_cache.poll_interval_seconds": "Prefetch poll interval.",
    "data_cache.lookahead": "How many upcoming queued tasks are inspected.",
    "data_cache.package_spec": "Where the worker installs `clearml-colab-prefetch` from.",
    "data_cache.install_aria2": "Install `aria2` for parallel range downloads.",
    "data_cache.local_map": "Dataset key to an existing directory: symlinked, never downloaded.",
    "data_cache.local_search_dirs": "Directories searched for existing dataset copies by name.",
    "keepalive.tick_seconds": "Seconds between kernel heartbeats.",
    "keepalive.rotate_seconds": "Rotate the Jupyter kernel after this long.",
    "keepalive.exec_timeout_seconds": "Timeout of one heartbeat exec; above rotate plus tick.",
    "keepalive.os_timeout_seconds": "OS-level timeout; must exceed exec timeout.",
    "keepalive.max_consecutive_misses": "Missed heartbeats before the session counts as lost.",
    "bootstrap.exec_timeout_seconds": "Timeout for the bootstrap script itself.",
    "bootstrap.os_timeout_seconds": "Timeout for the bootstrap process; above the exec timeout.",
}

ACCOUNTS: list[tuple[str, str, str]] = [
    ("name", "str", "Account name; `[A-Za-z0-9][A-Za-z0-9._-]{0,31}`. Required."),
    (
        "credentials_file",
        'str = ""',
        "ADC JSON for this account (exported as the credentials file).",
    ),
    (
        "config_path",
        'str = ""',
        "CLI session store; default `state_dir/accounts/<name>/sessions.json`.",
    ),
    ("auth_mode", 'str = ""', "Per-account auth mode; empty uses `colab.auth_mode`."),
    ("max_l4", "int | None = None", "Per-account L4 cap; `None` uses `max_account_l4`."),
    ("max_tpu", "int | None = None", "Per-account TPU cap; `None` uses `max_account_tpu`."),
    ("priority", "int = 0", "Lower is preferred by the `priority` policy."),
    ("enabled", "bool = True", "Disabled accounts are skipped."),
]


def _default_text(field: dataclasses.Field[object]) -> str:
    if field.default is not dataclasses.MISSING:
        return f"`{field.default!r}`"
    factory: Callable[[], object] | None = None
    if field.default_factory is not dataclasses.MISSING:
        factory = field.default_factory
    value = factory() if factory is not None else None
    if field.name == "data_prefetch_package_spec":
        return "`git+https://github.com/rxho/clearml-colab-autoscaler.git`"
    return f"`{value!r}`"


def _type_text(annotation: object) -> str:
    name = str(annotation).replace("typing.", "")
    if name.startswith("list["):
        return "list[str] or comma-separated string"
    if name.startswith("dict[str, str]"):
        return "mapping[str, str]"
    if name.startswith("dict[str, list[str]]"):
        return "mapping[str, list[str]]"
    if name.startswith("dict[str, float]"):
        return "mapping[str, float]"
    return name


def render() -> str:
    types: dict[str, object] = {
        f.name: f.type for f in dataclasses.fields(config_module.ScalerConfig)
    }
    defaults = {f.name: _default_text(f) for f in dataclasses.fields(config_module.ScalerConfig)}
    alias = {field: env for env, field in config_module._CLEARML_ENV.items()}
    lines = [
        "# Configuration reference",
        "",
        "Every key under `clearml:`, `colab:`, `scaler:`, `data_cache:`, `keepalive:`, and",
        "`bootstrap:`. Unknown keys are rejected. This page is generated from",
        "`src/clearml_colab_autoscaler/config.py` by `scripts/gen_config_docs.py`, and a unit",
        "test fails when the two disagree.",
        "",
        "## Environment overrides",
        "",
        "Every field can be set with `COLAB_SCALER_<FIELD>` in upper case, for example",
        "`COLAB_SCALER_MIN_CU_BALANCE=20`. Lists and mappings take JSON (`COLAB_SCALER_ACCOUNTS`,",
        "`COLAB_SCALER_QUEUE_TIER_FALLBACK`); plain lists also accept a comma-separated string.",
        "An environment value always wins over the YAML file.",
        "",
        "`colab.accounts` entries also read from JSON: "
        "`[{'name': 'primary', 'credentials_file': '/etc/colab/primary.json'}]`.",
        "",
        "## `clearml`",
        "",
        "| Key | Type | Default | Env | Description |",
        "| --- | --- | --- | --- | --- |",
    ]
    by_field = {
        config_module._SECTIONS[path.split(".", 1)[0]][path.split(".", 1)[1]]: text
        for path, text in DESCRIPTIONS.items()
    }
    order = ["clearml", "colab", "scaler", "data_cache", "keepalive", "bootstrap"]
    for section in order:
        if section != "clearml":
            lines += [
                f"## `{section}`",
                "",
                "| Key | Type | Default | Env | Description |",
                "| --- | --- | --- | --- | --- |",
            ]
        for key, field_name in config_module._SECTIONS[section].items():
            path = f"{section}.{key}"
            # A few YAML keys have an accepted alias (`bin` and `colab_bin`).
            description = DESCRIPTIONS.get(path) or by_field[field_name]
            env = alias.get(field_name)
            env_text = f"`COLAB_SCALER_{field_name.upper()}`"
            if env:
                env_text += f" or `{env}`"
            if section == "colab" and key == "accounts":
                lines.append(
                    f"| `{key}` | list[account] | `[]` | {env_text} | {description} See below. |"
                )
                continue
            default = defaults[field_name] if field_name in defaults else "`''`"
            lines.append(
                f"| `{key}` | {_type_text(types.get(field_name))} | {default} | {env_text} | "
                f"{description} |"
            )
        lines.append("")
        if section == "colab":
            lines += [
                "### `colab.accounts` entries",
                "",
                "| Key | Type and default | Description |",
                "| --- | --- | --- |",
                *[f"| `{name}` | `{typ}` | {text} |" for name, typ, text in ACCOUNTS],
                "",
            ]
    return "\n".join(lines) + "\n"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(render(), encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
