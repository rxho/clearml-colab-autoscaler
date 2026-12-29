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
POOLS_DEFAULT = "[{'name': 'default', 'queues': ['default'], 'tiers': ['L4', 'T4']}]"
TARGET = ROOT / "docs" / "reference" / "configuration.md"
TARGET_ZH = ROOT / "docs" / "reference" / "configuration.zh.md"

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
    "colab.colab_bin": "Alias for `bin`.",
    "colab.auth_mode": "Auth mode passed as `colab --auth=<mode>`.",
    "colab.accounts": "Optional account list; omit for single-account behavior.",
    "pools.pools": "Pools of queues with their tiers; served in order.",
    "colab.session_prefix": "Session name prefix. `spin_down` refuses anything else.",
    "colab.resource_name": "Worker-id resource label for GPU tiers.",
    "colab.tpu_resource_name": "Worker-id resource label for TPU tiers.",
    "colab.tier_limits": "Per-account cap per tier, over every active session of that tier.",
    "colab.high_mem_tiers": "GPU tiers requested with `--high-mem`. TPU tiers never take it.",
    "colab.max_account_gpu": "Per-account cap on every active GPU session; `None` is no cap.",
    "colab.max_account_tpu": "Per-account cap on every active TPU session; `None` is no cap.",
    "colab.create_request_timeout_seconds": "`COLAB_CLI_REQUEST_TIMEOUT` for `colab new`.",
    "colab.extra_vm_bash_script": "Extra bash appended to the bootstrap script.",
    "scaler.max_workers": "Cap on managed plus booting sessions; external workers do not count.",
    "scaler.high_priority_queues": "Queues that preempt others; their tasks are never preempted.",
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
    "scaler.idle_timeout_minutes": "Idle time before a worker is stopped; pools may override it.",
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
    "scaler.tier_min_cu_balance": "Per-tier balance floor; strictest of global, pool, tier wins.",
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
    ("tier_limits", "dict[str, int] = {}", "Merged over `colab.tier_limits` for this account."),
    ("max_gpu", "int | None = None", "Per-account GPU cap; `None` uses `max_account_gpu`."),
    ("max_tpu", "int | None = None", "Per-account TPU cap; `None` uses `max_account_tpu`."),
    ("priority", "int = 0", "Lower is preferred by the `priority` policy."),
    ("enabled", "bool = True", "Disabled accounts are skipped."),
]

POOLS: list[tuple[str, str, str]] = [
    ("name", "str", "Unique, non-empty, no `:` or `/`. Required."),
    (
        "queues",
        "list[str]",
        "ClearML queues this pool owns, in priority order. Required; a queue has one owner.",
    ),
    (
        "tiers",
        "list[str]",
        "Colab tiers tried in order. Required; GPU and TPU tiers never share a pool.",
    ),
    (
        "extra_queues",
        "list[str] = []",
        "Queues of the same accelerator family that this pool's workers also drain.",
    ),
    (
        "max_workers",
        "int | None = None",
        "Cap on this pool's sessions; `None` leaves only the global cap.",
    ),
    (
        "idle_timeout_minutes",
        "float | None = None",
        "`None` uses `scaler.idle_timeout_minutes`; `0` keeps this pool's workers warm.",
    ),
    (
        "min_cu_balance",
        "float | None = None",
        "Balance floor for this pool; the strictest of global, pool, and tier applies.",
    ),
]


# ---------------------------------------------------------------------------
# Simplified Chinese. Types, defaults, and env vars are shared with English;
# only this prose differs, so the two pages cannot drift apart.
# ---------------------------------------------------------------------------

DESCRIPTIONS_ZH: dict[str, str] = {
    "clearml.api_server": "scaler 直连的 ClearML API 地址（内网）。",
    "clearml.web_server": "scaler 直连的 ClearML Web 地址。",
    "clearml.files_server": "scaler 直连的 ClearML 文件服务地址。",
    "clearml.worker_api_server": "下发给 Colab VM 的公网 API 地址；留空则用 `api_server`。",
    "clearml.worker_web_server": "下发给 Colab VM 的公网 Web 地址；留空则用 `web_server`。",
    "clearml.worker_files_server": "下发给 Colab VM 的公网文件地址；留空则用 `files_server`。",
    "clearml.access_key": "ClearML API access key，建议通过环境变量注入。",
    "clearml.secret_key": "ClearML API secret key，建议通过环境变量注入。",
    "clearml.auth_token": "ClearML auth token，设置后替代 access/secret key。",
    "clearml.git_user": "写入 VM `clearml.conf` 的 Git 用户名。",
    "clearml.git_pass": "写入 VM `clearml.conf` 的 Git 密码。",
    "clearml.extra_clearml_conf": "原样追加到 VM `/root/clearml.conf` 末尾的内容。",
    "clearml.workers_prefix": "scaler 托管的 ClearML worker id 前缀。",
    "clearml.docker_image": "传给 `clearml-agent` 的 Docker 镜像；留空用 agent 默认值。",
    "clearml.tags": "Colab agent 接受的任务标签，逗号分隔。",
    "colab.bin": "`google-colab-cli` 可执行文件。",
    "colab.colab_bin": "`bin` 的兼容别名。",
    "colab.auth_mode": "以 `colab --auth=<mode>` 传入的认证方式。",
    "colab.accounts": "可选的账号列表；省略即单账号模式。",
    "pools.pools": "队列与其档位的分组，按声明顺序服务。",
    "colab.session_prefix": "会话名前缀，`spin_down` 拒绝停止其他前缀的会话。",
    "colab.resource_name": "GPU 档位在 worker id 中的资源标签。",
    "colab.tpu_resource_name": "TPU 档位在 worker id 中的资源标签。",
    "colab.tier_limits": "单账号各档位的会话上限，按该档位全部活跃会话计数。",
    "colab.high_mem_tiers": "需要加 `--high-mem` 的 GPU 档位；TPU 档位从不添加。",
    "colab.max_account_gpu": "单账号 GPU 会话总上限，包含非托管会话；`None` 表示不限。",
    "colab.max_account_tpu": "单账号 TPU 会话总上限，包含非托管会话；`None` 表示不限。",
    "colab.create_request_timeout_seconds": "`colab new` 的超时；冷启动 TPU 很慢。",
    "colab.extra_vm_bash_script": "追加到 bootstrap 脚本末尾的 bash 片段。",
    "scaler.max_workers": "托管会话加启动中会话的上限；外部 worker 不计入。",
    "scaler.high_priority_queues": "可触发抢占的队列；其中的任务永不被抢占。",
    "scaler.preemptible_queues": "其中带标签的任务可被抢占的队列。",
    "scaler.preemptible_tag": "标记任务可被抢占的标签。",
    "scaler.enable_preemption": "启用抢占，默认关闭，还需任务带标签。",
    "scaler.preemption_wait_seconds": "被抢占的任务可自行结束的时间，超时才 reset。",
    "scaler.free_worker_grace_seconds": "等待空闲外部 worker 的时间，超时才付费开 VM。",
    "scaler.min_queue_wait_seconds": "任务排队多久之后才允许新建 VM。",
    "scaler.worker_online_timeout_seconds": "最近上报在此时间内的 worker 视为在线。",
    "scaler.boot_grace_seconds": "启动中的会话超过该时长仍未就绪即判为失败。",
    "scaler.spin_up_cooldown_seconds": "同一 lane 两次 spin-up 的最小间隔。",
    "scaler.max_alloc_backoff_seconds": "分配失败后的退避上限，避免阻塞其他 lane。",
    "scaler.idle_timeout_minutes": "空闲 worker 多久后停止；pool 可单独覆盖。",
    "scaler.enable_gpu_upgrade": "启用「先申请、后切换」的在线 GPU 升配。",
    "scaler.upgrade_queue": "升配后的克隆任务入队的队列。",
    "scaler.upgrade_tag": "带此标签的运行中任务才允许升配。",
    "scaler.upgrade_from_tiers": "任务从哪些档位升配。",
    "scaler.upgrade_to_tiers": "任务升配到哪些档位。",
    "scaler.upgrade_probe_interval_seconds": "两次升配探测之间的间隔。",
    "scaler.upgrade_min_runtime_seconds": "任务至少运行多久后才参与升配探测。",
    "scaler.upgrade_stop_grace_seconds": "等待源任务停止并释放 worker 的时间。",
    "scaler.upgrade_verify_seconds": "等待克隆任务开始迭代后再释放源会话。",
    "scaler.max_worker_age_hours": "托管 worker 的老化时间，空闲后即停止。",
    "scaler.poll_interval_seconds": "两次 reconcile tick 的间隔秒数。",
    "scaler.enable_monitor": "启用 ClearML 算力池监控任务。",
    "scaler.monitor_interval_seconds": "两次监控上报之间的间隔。",
    "scaler.monitor_project": "监控任务所在的 ClearML 项目。",
    "scaler.monitor_task_name": "监控任务名称。",
    "scaler.min_cu_balance": "总余额低于该值时不再新建 VM，`0` 表示关闭。",
    "scaler.tier_min_cu_balance": "按档位的余额下限；全局、pool、档位三者取最严。",
    "scaler.warm_idle_alert_minutes": "常驻 GPU 空闲超过该时长且队列有任务时告警。",
    "scaler.underutil_gpu_pct": "`GPU_UNDERUTILIZED` 的利用率阈值。",
    "scaler.underutil_power_pct": "`GPU_UNDERUTILIZED` 的功耗阈值（占 TDP 的百分比）。",
    "scaler.underutil_alert_minutes": "同时低于两个阈值持续多久才告警。",
    "scaler.tier_tdp_watts": "各 GPU 档位的 TDP，用于计算功耗占 TDP 的百分比。",
    "scaler.tier_cu_per_hour": "各档位每小时的 CU 消耗，用于估算开销。",
    "scaler.orphan_recovery_mode": "`clone_if_progress`、`always_clone` 或 `reset`。",
    "scaler.async_spin_up": "各 lane 在后台线程中 spin-up；`--once` 仍为同步。",
    "scaler.account_selection_policy": "`highest_balance`、`priority` 或 `round_robin`。",
    "scaler.orphan_cleanup_delay_seconds": "创建请求超时后继续观察 `[?]` 端点多久。",
    "scaler.ghost_worker_grace_seconds": "托管 worker 消失后多久恢复其任务，`0` 表示关闭。",
    "scaler.max_orphan_recoveries": "同一任务谱系最多恢复几次，超过即告警。",
    "scaler.metrics_port": "`/healthz` 与 `/metrics` 的 HTTP 端口，`0` 表示关闭。",
    "scaler.metrics_bind": "HTTP 服务监听的地址。",
    "scaler.health_stale_seconds": "上一次 tick 超过该时长后 `/healthz` 返回 503。",
    "scaler.webhook_url": "告警 webhook 地址，属于凭据，日志中一律脱敏。",
    "scaler.webhook_format": "`generic`、`slack`、`discord` 或 `feishu`。",
    "scaler.webhook_cooldown_seconds": "同一事件、同一对象两次告警之间的最小间隔。",
    "scaler.webhook_timeout_seconds": "单次 webhook 投递的 HTTP 超时。",
    "scaler.monitor_forward_logs": "把脱敏后的告警与生命周期事件转发到监控任务控制台。",
    "scaler.state_dir": "`state.json` 与各账号 CLI 会话存储所在的目录。",
    "data_cache.enable_prefetch": "在每台 VM 上启动 `clearml-colab-prefetch`。",
    "data_cache.cache_root": "worker 上的下载缓存根目录。",
    "data_cache.mount_root": "数据集的挂载目录。",
    "data_cache.min_free_gb": "磁盘剩余空间下限（GiB），低于则停止下载。",
    "data_cache.min_free_pct": "磁盘剩余空间下限（百分比）。",
    "data_cache.max_cache_gb": "触发 LRU 淘汰的缓存上限，`0` 表示不限。",
    "data_cache.connections": "单个下载的并发连接数。",
    "data_cache.poll_interval_seconds": "预取守护进程的轮询间隔。",
    "data_cache.lookahead": "向前检查多少个排队任务的数据集。",
    "data_cache.package_spec": "worker 安装 `clearml-colab-prefetch` 所用的包来源。",
    "data_cache.install_aria2": "安装 `aria2` 以进行并行分片下载。",
    "data_cache.local_map": "数据集 key 到已有目录的映射：直接软链，不下载。",
    "data_cache.local_search_dirs": "按名称搜索已有数据集副本的目录。",
    "keepalive.tick_seconds": "两次 kernel 心跳之间的间隔。",
    "keepalive.rotate_seconds": "Jupyter kernel 多久轮换一次。",
    "keepalive.exec_timeout_seconds": "单次心跳 exec 的超时，须大于 rotate 加 tick。",
    "keepalive.os_timeout_seconds": "操作系统层超时，须大于 exec 超时。",
    "keepalive.max_consecutive_misses": "连续漏掉几次心跳后会话视为失联。",
    "bootstrap.exec_timeout_seconds": "bootstrap 脚本本身的超时。",
    "bootstrap.os_timeout_seconds": "bootstrap 进程的超时，须大于 exec 超时。",
}

ACCOUNTS_ZH: list[tuple[str, str, str]] = [
    ("name", "str", "账号名，须匹配 `[A-Za-z0-9][A-Za-z0-9._-]{0,31}`，必填。"),
    (
        "credentials_file",
        'str = ""',
        "该账号的 ADC JSON，导出为 `GOOGLE_APPLICATION_CREDENTIALS`。",
    ),
    ("config_path", 'str = ""', "CLI 会话存储，默认在 `state_dir/accounts/<name>/` 下。"),
    ("auth_mode", 'str = ""', "账号级认证方式；留空则沿用 `colab.auth_mode`。"),
    ("tier_limits", "dict[str, int] = {}", "叠加在 `colab.tier_limits` 之上的账号级档位上限。"),
    ("max_gpu", "int | None = None", "账号级 GPU 总上限；`None` 表示用 `max_account_gpu`。"),
    ("max_tpu", "int | None = None", "账号级 TPU 总上限；`None` 表示用 `max_account_tpu`。"),
    ("priority", "int = 0", "`priority` 策略下数值越小越优先。"),
    ("enabled", "bool = True", "设为 false 的账号会被跳过。"),
]

POOLS_ZH: list[tuple[str, str, str]] = [
    ("name", "str", "唯一、非空，不含 `:` 或 `/`，必填。"),
    (
        "queues",
        "list[str]",
        "该 pool 拥有的 ClearML 队列，按优先级排列，必填；一个队列只属于一个 pool。",
    ),
    (
        "tiers",
        "list[str]",
        "依次尝试的 Colab 档位，必填；GPU 与 TPU 档位不能同属一个 pool。",
    ),
    (
        "extra_queues",
        "list[str] = []",
        "同一加速器类型下，该 pool 的 worker 顺带消费的其他队列。",
    ),
    ("max_workers", "int | None = None", "该 pool 的会话上限；`None` 表示只受全局上限约束。"),
    (
        "idle_timeout_minutes",
        "float | None = None",
        "`None` 用 `scaler.idle_timeout_minutes`；`0` 表示该 pool 的 worker 常驻。",
    ),
    (
        "min_cu_balance",
        "float | None = None",
        "该 pool 的余额下限；全局、pool、档位三者取最严。",
    ),
]

TYPE_TEXT_ZH = {
    "list": "list[str] 或逗号分隔的字符串",
    "dict[str, str]": "mapping[str, str]",
    "dict[str, list[str]]": "mapping[str, list[str]]",
    "dict[str, float]": "mapping[str, float]",
    "dict[str, int]": "mapping[str, int]",
}

TEXT_ZH = {
    "title": "# 配置参考",
    "intro": [
        "`clearml:`、`colab:`、`pools:`、`scaler:`、`data_cache:`、`keepalive:` 与 `bootstrap:`",
        "下的全部配置项。",
        "未知 key 会被拒绝。本页由 `scripts/gen_config_docs.py` 从",
        "`src/clearml_colab_autoscaler/config.py` 生成，二者不一致时单测会失败。",
    ],
    "env_title": "## 环境变量覆盖",
    "env_body": [
        "每个字段都可以用大写的 `COLAB_SCALER_<FIELD>` 设置，例如",
        "`COLAB_SCALER_MIN_CU_BALANCE=20`。列表和映射使用 JSON（`COLAB_SCALER_ACCOUNTS`、",
        "`COLAB_SCALER_POOLS`、`COLAB_SCALER_TIER_MIN_CU_BALANCE`），",
        "普通列表也接受逗号分隔的字符串。",
        "环境变量的值始终优先于 YAML 文件。",
        "",
        "`colab.accounts` 同样可用 JSON 设置："
        "`[{'name': 'primary', 'credentials_file': '/etc/colab/primary.json'}]`。",
    ],
    "header": "| 字段 | 类型 | 默认值 | 环境变量 | 说明 |",
    "see_below": "见下文。",
    "or": " 或 ",
    "accounts_title": "### `colab.accounts` 条目",
    "accounts_header": "| 字段 | 类型与默认值 | 说明 |",
    "pools_title": "## `pools`",
    "pools_intro": [
        "一个 pool 把一组队列和它们可申请的 Colab 档位绑在一起。省略时只有一个",
        "`default` pool：队列 `default`，档位 `L4`、`T4`。pool 按声明顺序服务，",
        "队列属于且仅属于一个 pool，每个 pool 只用一种加速器（GPU 或 TPU）。",
        "`extra_queues` 让高档位 pool 的 worker 在空闲时顺带消费同类型的其他队列。",
    ],
    "pools_entries_title": "### `pools` 条目",
}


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


def _type_text(annotation: object, zh: bool = False) -> str:
    name = str(annotation).replace("typing.", "")
    if name.startswith("list["):
        return TYPE_TEXT_ZH["list"] if zh else "list[str] or comma-separated string"
    for prefix in ("dict[str, str]", "dict[str, list[str]]", "dict[str, float]"):
        if name.startswith(prefix):
            return TYPE_TEXT_ZH[prefix]
    return name


TEXT_EN = {
    "title": "# Configuration reference",
    "intro": [
        "Every key under `clearml:`, `colab:`, `pools:`, `scaler:`, `data_cache:`, `keepalive:`,",
        "and `bootstrap:`. Unknown keys are rejected. This page is generated from",
        "`src/clearml_colab_autoscaler/config.py` by `scripts/gen_config_docs.py`, and a unit",
        "test fails when the two disagree.",
    ],
    "env_title": "## Environment overrides",
    "env_body": [
        "Every field can be set with `COLAB_SCALER_<FIELD>` in upper case, for example",
        "`COLAB_SCALER_MIN_CU_BALANCE=20`. Lists and mappings take JSON (`COLAB_SCALER_ACCOUNTS`,",
        "`COLAB_SCALER_POOLS`, `COLAB_SCALER_TIER_MIN_CU_BALANCE`); plain lists also accept a",
        "comma-separated string.",
        "An environment value always wins over the YAML file.",
        "",
        "`colab.accounts` entries also read from JSON: "
        "`[{'name': 'primary', 'credentials_file': '/etc/colab/primary.json'}]`.",
    ],
    "header": "| Key | Type | Default | Env | Description |",
    "see_below": " See below.",
    "or": " or ",
    "accounts_title": "### `colab.accounts` entries",
    "accounts_header": "| Key | Type and default | Description |",
    "pools_title": "## `pools`",
    "pools_intro": [
        "A pool binds a group of queues to the Colab tiers they may request. Without",
        "a `pools:` block one `default` pool exists: queue `default`, tiers `L4` and `T4`.",
        "Pools are served in declaration order, every queue belongs to exactly one pool,",
        "and a pool uses a single accelerator family (GPU or TPU). `extra_queues` lets a",
        "larger-tier pool drain queues of the same family when its workers are idle.",
    ],
    "pools_entries_title": "### `pools` entries",
}


def render(lang: str = "en") -> str:
    """Render the reference in English (default) or Simplified Chinese."""
    zh = lang == "zh"
    text = TEXT_ZH if zh else TEXT_EN
    descriptions, accounts = (DESCRIPTIONS_ZH, ACCOUNTS_ZH) if zh else (DESCRIPTIONS, ACCOUNTS)
    pool_entries = POOLS_ZH if zh else POOLS
    types: dict[str, object] = {
        f.name: f.type for f in dataclasses.fields(config_module.ScalerConfig)
    }
    defaults = {f.name: _default_text(f) for f in dataclasses.fields(config_module.ScalerConfig)}
    alias = {field: env for env, field in config_module._CLEARML_ENV.items()}
    lines = [text["title"], "", *text["intro"], "", text["env_title"], "", *text["env_body"], ""]
    by_field = {
        config_module._SECTIONS[path.split(".", 1)[0]][path.split(".", 1)[1]]: prose
        for path, prose in descriptions.items()
        if path.split(".", 1)[0] in config_module._SECTIONS
    }
    rule = "| --- | --- | --- | --- | --- |"
    for section in ["clearml", "colab", "scaler", "data_cache", "keepalive", "bootstrap"]:
        lines += [f"## `{section}`", "", text["header"], rule]
        for key, field_name in config_module._SECTIONS[section].items():
            path = f"{section}.{key}"
            # A few YAML keys have an accepted alias (`bin` and `colab_bin`).
            description = descriptions.get(path) or by_field[field_name]
            env = alias.get(field_name)
            env_text = f"`COLAB_SCALER_{field_name.upper()}`"
            if env:
                env_text += f"{text['or']}`{env}`"
            if section == "colab" and key == "accounts":
                lines.append(
                    f"| `{key}` | list[account] | `[]` | {env_text} | "
                    f"{description}{text['see_below']} |"
                )
                continue
            default = defaults[field_name] if field_name in defaults else "`''`"
            lines.append(
                f"| `{key}` | {_type_text(types.get(field_name), zh)} | {default} | {env_text} | "
                f"{description} |"
            )
        lines.append("")
        if section == "colab":
            lines += [
                text["accounts_title"],
                "",
                text["accounts_header"],
                "| --- | --- | --- |",
                *[f"| `{name}` | `{typ}` | {prose} |" for name, typ, prose in accounts],
                "",
                text["pools_title"],
                "",
                *text["pools_intro"],
                "",
                text["header"],
                rule,
                f"| `pools` | list[pool] | `{POOLS_DEFAULT}` | `COLAB_SCALER_POOLS` | "
                f"{descriptions['pools.pools']}{text['see_below']} |",
                "",
                text["pools_entries_title"],
                "",
                text["accounts_header"],
                "| --- | --- | --- |",
                *[f"| `{name}` | `{typ}` | {prose} |" for name, typ, prose in pool_entries],
                "",
            ]
    return "\n".join(lines) + "\n"


def render_zh() -> str:
    return render(lang="zh")


def main() -> None:
    for target, text in ((TARGET, render()), (TARGET_ZH, render_zh())):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
