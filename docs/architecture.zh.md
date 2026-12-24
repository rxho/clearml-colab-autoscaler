# 架构

## 1. 目标与范围

构建一个干净、可开源、达到生产级别的 **ClearML `CloudDriver` 插件 + Colab GPU 池 Autoscaler**，底层依赖 `google-colab-cli`（`colab --auth=adc`），既可以作为 Docker Compose 服务与自托管的 ClearML 服务器并列运行，也可以在本地通过 `uv` 运行。

本仓库是一个独立的、可直接开源的项目（英文代码库、Conventional Commits、MIT 许可证，不含任何私有凭据或项目特定逻辑）。

## 2. 核心设计要求

### 2.1 兼容官方 ClearML `CloudDriver`（`src/clearml_colab_autoscaler/driver.py`）
实现 `ColabDriver(CloudDriver)`，继承 `clearml.automation.cloud_driver.CloudDriver`（已针对 `clearml>=2.4.0` 验证），使用 `@attr.s` 装饰（与上游 `CloudDriver` 的 attrs 风格一致），实现全部 5 个 `@abstractmethod` 以及 `from_config`：

1. `kind(self) -> str`：返回 `"Colab"`。
2. `instance_type_key(self) -> str`：返回 `"gpu_tier"`。
3. `instance_id_command(self) -> str`：返回 `'echo "${COLAB_SESSION_NAME:-unknown}"'`。
4. `spin_up_worker(self, resource: dict, worker_prefix: str, queue_name: str, task_id: str) -> str | None`：
   - 支持**档位回退**（`tier_fallback`，默认 `["L4", "G4", "T4"]`，可通过 `resource.get("tier_fallback")` 或单个 `resource.get("gpu_tier")` 覆盖）。
   - **账号级 L4 上限保护**：在尝试 `L4` 之前，通过 `colab --auth=adc sessions` 列出所有活跃的 Colab 会话（包括 `manual-*` 这类非托管会话），并统计活跃的 `Hardware: L4` 会话。若 `active_l4 >= max_account_l4`（默认 `2`），则跳过 `L4`，继续尝试下一档（`G4`、`T4`）。
   - 生成唯一且不含冒号的 Colab 会话名：`{session_prefix}-{tier_lower}-{short_hex}`（例如 `cml-colab-l4-a1b2c3`），符合 ClearML 的 `WorkerId` 正则：
     `^(?P<prefix>[^:]+):(?P<name>[^:]+):(?P<instance_type>[^:]+)(:(?P<cloud_id>[^:/]+))?$`
     因此完整的 ClearML worker ID 为：
     `{workers_prefix}:{resource_name}:{tier}:{session_name}`（例如 `cml-colab:gpu:L4:cml-colab-l4-a1b2c3`）。
   - **绝不给 `colab new` 套用短超时**（以免 `POST /tun/m/assign` 产生不可见却仍在计费的孤儿会话）。始终在子进程环境中传入 `COLAB_CLI_ASSIGN_RETRIES=0`，使 `503` / `TooManyAssignmentsError` 快速、干净地返回。
   - 支持在配置后对 `T4` 使用可选的 `--high-mem`（`high_mem_tiers`，默认 `[]`，可配置）。
   - 会话分配成功后，通过 `colab --auth=adc exec -s <session> --timeout 300 -f <bootstrap_script>` 在 Colab VM 内引导 `clearml-agent`：
     - 写入 `/root/clearml.conf`，其中包含**面向 worker** 的 ClearML 服务器 URL（`worker_api_server`、`worker_web_server`、`worker_files_server`，留空时回退到 `api_server`/`web_server`/`files_server` —— 这一点至关重要：自托管服务器上的 scaler 访问的是局域网 `http://apiserver:8008`，而公网上的 Colab VM 必须访问公开的 `https://clearml-api...`！），以及 `access_key`、`secret_key`、可选的 `git_user`/`git_pass`、`agent.package_manager.system_site_packages: true`（复用 Colab 预装的 CUDA 版 PyTorch，而不是重新安装 3 GB 的 `torch`！），还有任意的 `extra_clearml_conf`。
     - 确保 `clearml-agent` 已安装（仅当尚不可导入时才执行 `python3 -m pip install -q --disable-pip-version-check clearml-agent`）。
     - 若有配置，运行可选的 `extra_vm_bash_script`。
     - 以 `nohup` 后台方式启动 `clearml-agent daemon --config-file /root/clearml.conf --queue <q1> <q2> ... --foreground`（输出重定向到 `/content/clearml_agent.log`），将 PID 保存到 `/content/clearml_agent.pid`，将元数据（`session_name`、`worker_id`、`tier`、`created_at_utc`）保存到 `/content/colab_scaler_meta.json`，并设置环境变量 `CLEARML_WORKER_ID=<worker_id>`。
     - 若显式传入了 `task_id`（兼容单任务的 `AutoScaler` 调用），可选择运行 `clearml-agent execute --id <task_id>`，或交给 daemon 领取；在池模式（`task_id=""`）下，daemon 按顺序监听所有优先级队列（`--queue colab-p0 colab-p1 colab-p2`）。
     - 若 VM 分配成功后引导失败，则在 `try/except` 清理块中立即调用 `spin_down_worker(session_name)`，确保不会留下白白消耗 CU 的孤儿 VM！
   - 通过 `KeepaliveManager` 为 `session_name` 启动一个轮换式 kernel keepalive 线程。
   - 返回 `session_name`（若所有档位都分配失败则返回 `None`），并暴露结构化元数据，使标准 `CloudDriver` 调用方与 `ColabPoolScaler` 都能无缝使用。
5. `spin_down_worker(self, instance_id: str) -> None`：
   - **严格的前缀保护**：若 `instance_id` 不以 `self.session_prefix`（默认 `"cml-colab-"`）开头，则拒绝执行（抛出 `ValueError`）。非托管的同级会话（例如 `manual-l4`、`notebook-t4`）绝对碰不得！
   - 停止该 `instance_id` 对应的任何活跃 `KeepaliveManager` 线程。
   - 执行 `colab --auth=adc stop -s <instance_id>`。
   - 通过 `colab --auth=adc sessions` 确认 `[<instance_id>]` 已不在列表中；若仍然存在，则重试一次 `stop` 并再次验证，验证仍失败时记录一条明确的错误日志。
6. **密钥与令牌脱敏（`src/clearml_colab_autoscaler/redact.py`）**：
   - 每个子进程的 stdout/stderr、异常消息和日志行都必须经过统一的脱敏器，遮蔽以下内容：
     - `proxy-token=[^\s&'"]+` -> `proxy-token=REDACTED`
     - `colab-runtime-proxy-token[^\s&'"]*` -> `colab-runtime-proxy-token=REDACTED`
     - 已注册或存在的 `secret_key` / `CLEARML_API_SECRET_KEY` / `git_pass` 值。

### 2.2 Colab CLI 封装与会话解析（`src/clearml_colab_autoscaler/colab_cli.py`）
对 `colab` 可执行文件的干净、可 mock 的封装（`colab_bin`，默认 `"colab"`，始终传入 `--auth=adc` 或可配置的 `auth_mode`）：
- 解析 `colab --auth=adc sessions` 中符合以下格式的行：
  `[<session_name>] <endpoint_id> | Hardware: <hw> | Shape: <shape> | Variant: <variant>`
  同时干净地忽略升级提示横幅（`[colab] A new version...`）和空行。
- **瞬时错误安全**：若 `colab sessions` 以非零状态退出（例如 `SSLEOFError`、网络超时），则抛出 `ColabTransientError` —— 绝不把瞬时 CLI 错误当作"0 个活跃会话"或"会话已消失"。
- **防孤儿的命令执行**：`create_session()` 绝不对 `colab new` 施加短暂的强杀超时；`stop_session()`、`list_sessions()` 和 `exec_file()` 都有明确且安全的超时（`exec_file` 强制 `os_timeout > exec_timeout > rotate_sec + tick_sec`，例如 `rotate=90s`、`tick=20s`、`exec_timeout=140s`、`os_timeout=175s`，硬超时时杀掉子进程的整个进程组）。

### 2.3 轮换式 Jupyter kernel keepalive（`src/clearml_colab_autoscaler/keepalive.py`）
Colab 的空闲回收器监控的是 Jupyter kernel 的活动，而不是脱离终端的 `nohup` 子进程（空闲 20-30 分钟后断开）。
- `KeepaliveManager` 为每个受管的活跃会话（`session_name`）管理一个 daemon 线程。
- 每次迭代通过 `colab --auth=adc exec -s <sess> --timeout 140 -f <hb_file>` 在远端 kernel 上运行一段极小的 Python 脚本：
  - 以 `20s` 为间隔持续 `90s`（`flush=True`），返回轻量的 agent 存活状态（`PID alive` / `PID dead`）。
  - 外层包裹 `os_timeout=175s`（在配置校验中强制不变式 `os_timeout > exec_timeout > rotate_sec + tick_sec`！），因此半开的 WebSocket 绝不会卡住到超过 Colab 的 20 分钟回收时限。
- 仅当 `list_sessions()` 成功（`exit 0`）且结果中不含 `[<sess>]` 时，才计入连续的真实失联；瞬时错误（`ColabTransientError`）会带退避重试，不会停止 keepalive 循环。
- scaler 启动或重启时，会从 `colab sessions` 中对账所有与 `session_prefix` 匹配的既有托管会话，并自动为它们挂上 keepalive 线程！

### 2.4 多优先级池 Autoscaler（`src/clearml_colab_autoscaler/scaler.py`）
`ColabPoolScaler` 编排 ClearML `APIClient` + `ColabDriver` + `KeepaliveManager`（复用 `clearml.automation.auto_scaler.WorkerId` 解析 worker ID）：

1. **优先级队列（`queues`，默认 `["colab-p0", "colab-p1", "colab-p2"]`）**：
   - 通过 `api_client.queues.get_all()` 按严格优先级顺序检查 ClearML 队列。
   - 通过 `api_client.workers.get_all()` 检查所有 worker。
   - 对在线 worker 分类（`now - last_report_time <= worker_online_timeout_seconds`，默认 `120s`）：
     - **托管 worker**：`WorkerId(w.id).prefix == config.workers_prefix`（且 `session_name = wid.cloud_id`）。
     - **外部（免费）worker**：监听任一已配置队列的其他所有在线 worker（例如 `external-gpu-1:gpu0`）。
2. **免费 worker 宽限期（`free_worker_grace_seconds`，默认 `60s`，另加 `min_queue_wait_seconds`，默认 `15s`）**：
   - 若队列 `Q` 中有排队任务：
     - 检查监听 `Q` 的**外部在线 worker** 中是否有当前**空闲**的（`worker.task is None`）。
     - 若 `Q` 存在空闲的外部 worker，且 `Q` 中最早的排队条目等待时间 `< free_worker_grace_seconds`，则**不要启动付费的 Colab VM** —— 等免费 worker 来领取！
     - 即使没有空闲的外部 worker，也至少等待 `min_queue_wait_seconds`（可配置，默认 `15s`），避免对同一秒内即被领取的任务做出过度反应。
     - 同时从所需的扩容数量中扣除正在启动的 Colab worker（处于 `boot_grace_seconds` 内的 `booting_sessions`，默认 `300s`）以及当前空闲（非 draining 状态）的托管 worker，确保绝不过度配置！
3. **容量上限与扩容**：
   - 遵守 `max_workers`（默认 `2`，统计活跃的托管 Colab 会话 + 正在启动的会话，不计入外部免费 worker 和非托管的 Colab 会话）。
   - 遵守 `max_account_l4`（默认 `2`，统计 Colab 账号下所有活跃的 `Hardware: L4` 会话，包括非托管会话！）。
   - 遵守 `spin_up_cooldown_seconds`（默认 `30s`），并在某条通道的所有档位都分配失败时（例如 `503` / `TooManyAssignmentsError`）对该通道施加指数退避。上限为 `max_alloc_backoff_seconds`（默认 `120s`）。处于冷却或失败的通道不会阻塞同一 tick 内的其他通道。瞬时 TLS 错误使用基础冷却时间，且不增加失败计数。
   - 所有启动的 Colab worker 都按优先级顺序监听所有已配置的队列（`--queue colab-p0 colab-p1 colab-p2`），在不浪费启动时间的前提下最大化运行时的就地复用！
4. **空闲缩容（`idle_timeout_minutes`，默认 `15.0`）**：
   - 每当某个托管会话对应的 ClearML worker 处于 `task is None` 时，记录其 `idle_since`。
   - 当 `worker.task is not None` 时立即重置 `idle_since`。
   - 当 `now - idle_since >= idle_timeout_minutes * 60`，且受监控队列中没有等待任务（或空闲的托管 worker 数量超过待处理任务数）时，调用 `driver.spin_down_worker(session_name)`。
5. **15 小时优雅排空（`max_worker_age_hours`，默认 `15.0`）**：
   - Colab Pro+ 运行时的墙钟时间上限约为 24 小时；在 15 小时排空可留出 9 小时余量，让一次 6-8 小时的运行得以完成并上传。
   - 跟踪会话创建时间（持久化到 `state_dir` 下的一个小型本地 JSON 状态文件中，例如 `/var/lib/clearml-colab-autoscaler/state.json`，恢复时回退到 `first_seen_at`）。
   - 一旦某个托管会话达到 `age >= max_worker_age_hours`：
     - 将其标记为 **draining**。
     - 绝不强杀正在运行的任务！
     - 不把 draining 状态的 worker 计入可供新排队任务使用的空闲容量。
     - 一旦 `worker.task is None`，立即调用 `driver.spin_down_worker(session_name)`（绕过 `idle_timeout_minutes`），以便新的 worker 干净地接替。
     - 关停竞态保护：经验证的停止操作会把已死亡的 worker id 记录到 `recently_stopped_workers` 中保留 90 秒。若该 worker 刚把某个任务出队到 `in_progress`，scaler 会以 `force=True` 停止该任务，重置它（`force=True, clear_all=False`），恢复其 `org_pip`，并将其重新入队到原队列 —— 该任务以 `RECOVER_ORPHAN_TASK` 的形式重新出现，而不会变成僵尸任务。条目在时间窗口过后过期，属于进行中迁移的任务则绝不会被触碰。
6. **可选的安全抢占（`enable_preemption`，默认 `False`）**：
   - 仅当以下条件全部满足时才激活：
     1. `enable_preemption` 为 `True`。
     2. `high_priority_queues`（默认 `["colab-p0"]`）中的某任务已等待 `>= preemption_wait_seconds`（默认 `120s`）。
     3. 托管池已达到 `max_workers`，且该队列没有空闲的托管/外部 worker。
     4. 某个托管 worker 正在运行的任务，其队列属于 `preemptible_queues`（默认 `["colab-p2"]`），并且该任务的 `tags` 明确包含 `preemptible_tag`（默认 `"preemptible"`）。
   - 抢占顺序：
     1. `api_client.tasks.stop(task=task_id, status_reason="Preempted by higher-priority queue")`
     2. `api_client.tasks.reset(task=task_id, clear_all=False, delete_external_artifacts=False, delete_output_models=False)`
     3. `api_client.tasks.enqueue(task=task_id, queue_name=original_queue)`
   - 没有显式 `preemptible` 标签的任务绝不会被抢占。
7. **孤儿 / agent 失联恢复**：
   - 若某个托管 Colab 会话在 `colab sessions` 中存在 `> boot_grace_seconds`（`300s`），却未注册为在线的 ClearML worker，则通过 `driver.spin_down_worker(session_name)` 干净地停止它，确保僵尸 VM 不会悄无声息地烧 CU！
   - 反之，若某个托管会话从 `colab sessions` 中消失（exit 0），则清理其 keepalive 线程和本地状态。

### 2.5 配置与 CLI（`src/clearml_colab_autoscaler/config.py`、`cli.py`）
- 干净的 `dataclasses` + `PyYAML` 配置加载器，支持：
  - YAML 配置文件（`--config /path/to/config.yaml`）
  - 环境变量覆盖（`COLAB_SCALER_*` + 标准 `CLEARML_*` 变量）
- CLI 入口 `clearml-colab-autoscaler`：
  - `--config <path>`
  - `--dry-run`：执行完整的决策逻辑（查询 ClearML + `colab sessions`），记录它将会采取的确切动作（`WOULD_SPIN_UP`、`WOULD_SPIN_DOWN`、`WOULD_PREEMPT`、`WAIT_FREE_WORKER`），但不会创建/停止任何 Colab VM，也不会抢占任何任务！
  - `--once`：只运行一次对账 tick 后干净退出（适合冒烟测试和 CI）。
  - `--poll-interval <seconds>`（默认 `15`）。
  - 干净的 `SIGINT`/`SIGTERM` 处理：干净地关闭 keepalive 线程，但不会停止活跃的 Colab 会话（这样宿主机升级或容器重启就不会杀掉正在运行的训练任务！）。

## 3. 仓库布局

```text
clearml-colab-autoscaler/
├── mkdocs.yml                  # Material docs site, built with --strict in CI
├── docs/
│   ├── index.md, getting-started/, guides/, reference/
│   ├── assets/                 # cli-quickstart.svg, monitor-dashboard.svg
│   └── architecture.md
├── examples/
│   ├── quickstart_gpu/         # submit.py + train.py with MigrationHelper
│   ├── tpu_v5e_torch/          # in-process TorchTPU on tpu-p1
│   ├── cloud_driver_plugin/    # ColabDriver.from_scaler_config
│   └── docker-compose-stack/   # sidecar, Prometheus, multi-account config
├── scripts/
│   ├── healthcheck.py          # image HEALTHCHECK for /healthz
│   └── gen_config_docs.py      # regenerates docs/reference/configuration.md
├── README.md
├── LICENSE                       # MIT
├── .gitignore
├── .dockerignore
├── Dockerfile                    # Prebuilt image: uv base + google-colab-cli + package
├── pyproject.toml                # uv + hatchling, Python >=3.10; dev and docs groups
├── config.example.yaml           # Complete documented config template (zero secrets)
├── .github/
│   └── workflows/
│       ├── ci-docker.yml         # Test on Python 3.10-3.13, then publish to GHCR
│       ├── docs.yml             # mkdocs build --strict, then GitHub Pages
│       └── release.yml          # Tag-driven release
├── deploy/
│   └── compose.colab-scaler.yaml # Pull-only snippet for an existing ClearML stack
├── src/
│   └── clearml_colab_autoscaler/
│       ├── __init__.py
│       ├── __init__.py          # exports declare_datasets, ensure_datasets, MigrationHelper
│       ├── config.py            # ScalerConfig: YAML + COLAB_SCALER_* overrides
│       ├── redact.py            # secret, token, and webhook URL redaction
│       ├── colab_cli.py         # google-colab-cli wrapper and session parser
│       ├── auth.py              # zero-gcloud `auth login` (OAuth2 PKCE)
│       ├── keepalive.py         # rotating Jupyter kernel heartbeat
│       ├── monitor.py           # ClearML pool monitor task and diagnostics
│       ├── observability.py     # /healthz and Prometheus /metrics
│       ├── webhooks.py          # Webhook alerts
│       ├── migration.py         # task-side MigrationHelper
│       ├── dataset_cache.py     # DatasetCache, declare_datasets, ensure_datasets
│       ├── prefetch.py          # clearml-colab-prefetch daemon
│       ├── doctor.py            # doctor and status commands
│       ├── common.py            # ScalerAction and helpers shared by the scaler modules
│       ├── state.py              # ScalerState
│       ├── recovery.py           # OrphanRecoveryMixin
│       ├── upgrade.py            # UpgradeMixin
│       ├── spinup.py             # AsyncSpinUpMixin
│       ├── usage.py              # UsageMixin: combined pool usage
│       ├── driver.py             # Official ColabDriver(CloudDriver)
│       ├── bootstrap.py          # clearml.conf and bootstrap script rendering
│       ├── orphan_watch.py       # OrphanWatchMixin
│       └── cli.py                # run, auth, init-queues, doctor, status
└── tests/
    ├── test_redact.py
    ├── test_colab_cli.py
    ├── test_driver.py
    ├── test_keepalive.py
    └── test_scaler.py
```

## 4. 镜像与 Compose 部署

Docker 宿主机无需安装 Python、`uv` 或 `google-colab-cli`，也不应自行构建镜像。

`Dockerfile` 基于 `ghcr.io/astral-sh/uv:python3.12-bookworm-slim`，用 `uv tool install` 安装 `google-colab-cli`，复制 `pyproject.toml`、`README.md` 和 `src`，然后运行 `uv sync --no-dev --no-editable`。它设置了 `COLAB_SCALER_METRICS_PORT=9108` 和 `COLAB_SCALER_METRICS_BIND=127.0.0.1`，因此 `HEALTHCHECK` 开箱即用地通过环回地址探测 `/healthz`；除非为同机的 Prometheus 设置 `COLAB_SCALER_METRICS_BIND=0.0.0.0`，否则容器外无法访问任何端口。镜像入口为 `clearml-colab-autoscaler`，默认参数为 `--config /config/config.yaml`。OCI 标签指向 `https://github.com/rxho/clearml-colab-autoscaler`。

`.github/workflows/ci-docker.yml` 在每次 push 和 pull request 时运行测试。推送到 `main` 和 `v*` 标签时，还会构建 `linux/amd64` 和 `linux/arm64` 镜像并推送到 `ghcr.io/rxho/clearml-colab-autoscaler`。`main` 发布 `latest` 和 `sha-<short>`。`v*` 标签发布对应的语义化版本标签。

`deploy/compose.colab-scaler.yaml` 只拉取该镜像。把这段服务粘贴到现有的 ClearML `compose.yaml` 中，并复用其 `backend` 网络。可选的 `depends_on: [apiserver]` 可以等待 API 就绪。挂载仅限：

- `./config/colab-autoscaler.yaml:/config/config.yaml:ro`
- `./config/gcloud:/root/.config/gcloud:ro`（仅 `application_default_credentials.json`）
- `./data/colab-cli:/root/.config/colab-cli`（Colab CLI 会话状态）
- `./data/colab-autoscaler:/var/lib/clearml-colab-autoscaler`（scaler 状态）

没有源码挂载，没有 uv 缓存，也没有启动时的安装脚本。scaler 仍然访问局域网的 `http://apiserver:8008`，而 Colab VM 拿到的是公开的 `worker_*` HTTPS URL。`restart: unless-stopped` 和 `stop_grace_period: 30s` 保证信号处理正常生效。直接拉取 `ghcr.io/rxho/clearml-colab-autoscaler:latest` 即可；公开镜像无需登录镜像仓库。

队列需求只与监听该队列的空闲或启动中的 worker 进行匹配。`tier_queues` 在 `colab new` 返回所分配的档位之后才解析，因此回退得到的 T4 不会监听更大的通道。某档位的空闲超时设为 `0` 可让该 GPU 一直保温，直到达到 `max_worker_age_hours`。GPU 升级默认关闭，需设置 `enable_gpu_upgrade` 才启用。它先获取目标运行时，再以 `Upgrading GPU tier` 为由停止源 worker，然后只在任务报告 `stopped` 且源 worker 已释放它之后才克隆一次 —— `upgrade_stop_grace_seconds`（默认 `240`）限定这段等待时间，以保证最后一次检查点上传完成。克隆任务会恢复为源任务原始的 pip 需求（`org_pip`）：否则对于启用了 `system_site_packages` 的 worker，克隆任务拿到的将是数百个 agent 解析出的包，而不是用户自己的声明。父任务已捕获的产物会被记录，没有产物的父任务会在警告中被点名。已完成的源任务不会被克隆。训练代码可以用 `MigrationHelper` 响应停止信号并为父任务链发布 `latest_checkpoint`；它会注册 ClearML 的中止回调（默认 `MigrationHelper(abort_timeout_seconds=180)`），让 agent 的后台线程等待最后的上传完成，而不是立即杀掉进程。

## 可观测性与成本治理

每隔 `monitor_interval_seconds`（默认 `300`），scaler 查询一次 `colab usage` 获取计算单元余额和消耗速率，然后由 `PoolMonitor` 向一个长期存在的 ClearML 监控任务（`monitor_project` / `monitor_task_name`）发布一份快照。它从不调用 `Task.init()`：监控任务通过原生 API 查找或创建（`projects.get_all/create`、`tasks.get_all/create/started`），标量和日志记录通过 `events.add_batch` 写入；上传失败（例如任务被手动删除）只会清掉缓存的 id，下一轮会重建任务。一次 `tasks.get_all(id=[...], only_fields=["id","name","last_metrics"])` 调用即可从 `:monitor:gpu` 指标桶读出每个忙碌 worker 的 GPU 利用率、功耗、显存和温度。

发布的曲线包括：余额（CU）、总消耗与空转消耗拆分后的使用率（`tier_cu_per_hour` 按空闲的托管档位计算）、剩余小时数、槽位利用率加上平均 GPU 利用率和占 TDP 百分比的功耗（`tier_tdp_watts`，按档位；`2080ti` worker id 回退为 250 W）、按类别统计的 worker 数量与队列积压、连续空闲时间最长的 keep-warm 会话，以及各 worker 的 GPU 利用率/功耗序列。

三项诊断以 Python WARNING、监控任务上的 `log` 事件和 `state.json` 中的 `telemetry.alerts` 三种形式发出 —— 它们绝不会停止会话：`WARM_GPU_IDLE_SCHEDULING_FAULT`（某块 keep-warm GPU 空闲超过 `warm_idle_alert_minutes`，而其队列中仍有待处理工作）、`WARM_GPU_IDLE_DEMAND_DROUGHT`（处于空闲状态且所监听的队列全为空，因此以 `idle_burn` CU/小时白白消耗），以及 `GPU_UNDERUTILIZED`（某个忙碌 worker 的利用率低于 `underutil_gpu_pct`，且在存在 TDP 参考值时功耗低于 `underutil_power_pct`，持续至少 `underutil_alert_minutes`；负载一旦恢复，跟踪器立即重置）。

成本熔断读取最近一次已知的余额：`min_cu_balance > 0` 时，余额低于下限则以 `SKIP_LOW_BALANCE` 阻止所有新分配；`high_tier_min_cu_balance > 0` 时，仅从该次分配的档位列表中过滤掉 `G4`/`A100`/`H100`，使 `L4`/`T4` 继续提供服务。`colab usage` 的瞬时失败只记为警告，绝不打断调度。

## 5. 验证

贡献者可以在本地检查项目。测试会 mock `colab` 和 ClearML API，因此不会创建或停止真实的运行时。

1. `uv sync` 在 Python 3.10 到 3.13 上零错误干净安装。
2. `CUDA_VISIBLE_DEVICES='' uv run pytest -v` 通过单元测试，明确覆盖：
   - `isinstance(driver, CloudDriver)` 以及全部 5 个抽象方法 + `from_config` + `WorkerId` 正则兼容性。
   - 在 `503` / `TooManyAssignmentsError` 时的 `L4 -> G4 -> T4` 档位回退。
   - 账号级 L4 上限（`max_account_l4=2`）统计非托管的同级会话（`manual-l4`），并在达到上限时跳过 `L4`。
   - 严格的前缀保护：`spin_down_worker("manual-l4")` 抛出 `ValueError`，且绝不调用 `colab stop`。
   - 引导失败时的孤儿清理（`colab new` 成功，`exec` 引导失败 -> 立即 `colab stop` + 验证）。
   - 免费 worker 宽限期：任务等待 `< 60s` 且存在空闲的外部 worker（`external-gpu-1:gpu0`）时不启动 Colab；任务等待 `>= 60s`（或外部 worker 忙碌时）启动 Colab。
   - 优先级队列（`colab-p0`、`colab-p1`、`colab-p2`）以确切顺序传给 `clearml-agent daemon --queue`。
   - `idle_timeout_minutes` 之后的空闲缩容 + `colab sessions` 验证（包括若仍存在则重试一次）。
   - 16 小时优雅排空：正在运行的任务不会被杀；worker 一旦空闲立即停止。
   - 安全抢占：`p0` 在 `max_workers` 下等待超过宽限期时，带 `preemptible` 标签的 `p2` 任务被停止/重置（`delete_external_artifacts=False`）/重新入队；不带 `preemptible` 标签的 `p2` 任务绝不会被抢占。
   - Keepalive 防死锁的超时不变式（`os_timeout > exec_timeout > rotate_sec + tick_sec`）、启动时对既有 `cml-colab-*` 会话的恢复，以及对 `colab sessions` 瞬时错误的韧性。
   - 令牌与密钥脱敏（`proxy-token=...`、`secret_key`、`git_pass`）。
   - `--dry-run --once` CLI 路径无副作用地干净执行。
3. `uv run ruff check src tests` 通过，0 条警告或错误。
4. 开发期间不要对真实账号运行 `colab new` 或 `colab stop`。运行测试套件时保持 `CUDA_VISIBLE_DEVICES` 为空，以免占用本地 GPU。

## 声明式数据集装载（v0.4.0）

任务通过 `declare_datasets(task, specs)` 一次性声明数据集，该函数校验键（`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`），只允许 `http(s)` URL，并发布一个干净的 YAML `datasets` 配置对象。运行时，训练脚本调用 `ensure_datasets(task)`，得到 `{key: mount_path}`，其中每个数据集都已就位。

每个键的查找优先级：(1) 显式的 `local_map` 条目；(2) 在 `local_search_dirs` 中自动发现；(3) 命中 `<cache_root>/ready/<key>` 下的托管缓存 —— 每个都通过符号链接到位，零 HTTP 请求、零磁盘拷贝；(4) 只有到这一步才下载，下载在按键加的 `flock` 下进行，并与并发的预取合并。托管式 LRU 淘汰绝不触碰被 `local_map` 或 `local_search_dirs` 引用的路径，会跳过带有活跃 pin 的键（`pins/<key>.<pid>.pin`，已死进程的 pin 会被垃圾回收）、正被持有的锁，以及 `protected_keys`（worker 当前运行任务所声明的数据集）。

任何下载之前，磁盘水位保护会检查 `shutil.disk_usage(cache_root)`：`free >= max(min_free_gb GiB, total * min_free_pct / 100) + estimated`。后台预取器（`mode="prefetch"`，默认 25 GB / 15%）记录 `SKIP_PREFETCH_LOW_DISK` 且不下载任何内容；前台 `ensure_datasets`（`mode="hydrate"`，默认 5 GB / 5%）抛出 `InsufficientDiskSpaceError`，而不是因 `ENOSPC` 崩溃。

下载是并行的：有 `aria2c` 时使用它，否则使用标准库的 HTTP range 下载器，它以 `GET Range: bytes=0-0` 探测（预签名 GET URL 对 `HEAD` 常返回 403），当服务器返回 206 且文件不小于 8 MiB 时，并发获取互不重叠的字节区间写入预分配的文件，其余情况则流式复用 200 响应体。压缩包落在 `<cache_root>/staging/`，解压时进行 tar-slip/zip-slip 成员校验（拒绝绝对路径、`..`、越界链接；tar 使用 `filter="data"`），解压后立即删除，若已声明则做 sha256 校验，然后才原子地提升到 `ready/`。指纹对规范化后的 URL（去掉查询串和片段）求哈希，因此刷新后的预签名 URL 可以命中缓存而零重复下载，预签名令牌也绝不会出现在日志或 `.ready.json` 中。

可选的后台 daemon（`data_cache.enable_prefetch`，默认关闭；CLI 为 `clearml-colab-prefetch`）监听 worker 的队列，读取待处理任务的 `datasets` 配置（最多 `lookahead` 条），并在当前作业仍在运行时预先装载它们。它由 VM 引导过程作为非致命的伴随进程启动，并接收 `CLEARML_DATA_CACHE_ROOT`、`CLEARML_DATA_MOUNT_ROOT` 以及可选的 local-map/search-dir 环境变量，使每个任务继承相同的缓存设置。

## 原生 TPU 队列与保留产物的孤儿恢复（v0.5.0）

TPU 档位（`V5E1`、`V6E1`）是一等公民：若队列的 `queue_tier_fallback` 指定了 TPU 档位，会被校验为绝不混入 GPU 档位，`tier_queues` 条目按同一家族规则检查，GPU 升级路径拒绝跨家族的档位。`colab new --tpu <tier>` 负责开通运行时（绝不向 TPU 发送 `--high-mem`），worker id 使用 `tpu_resource_name`（例如 `cml-colab:tpu:V5E1:cml-colab-v5e1-abc123`），agent 以 `--cpu-only` 加 `PJRT_DEVICE=TPU` 启动，因为 VM 上没有 CUDA 设备。`max_account_tpu` 限制账号级的 TPU 并发数（包括非托管的同级会话），TPU 通道的退避独立于 GPU 通道，抢占绝不跨加速器家族，监控则对 TPU 跳过基于 NVML 的 TDP/低利用率逻辑，但仍通过 `tier_cu_per_hour` 计入其空转消耗。

孤儿恢复会保留产物。除了关停竞态（刚被停止的 worker 上最后出现的任务）之外，Colab 的突然驱逐现在也经由 `SESSION_GONE` 处理：消失会话的 worker id 被登记，其 `in_progress` 任务在同一 tick 内被恢复。恢复模式（`orphan_recovery_mode`）决定是克隆还是就地重置：`clone_if_progress`（默认）在任务已上传产物或 `last_iteration > 0` 时停止父任务并克隆（`tasks.clone(task=old_id, new_task_parent=old_id)`，恢复 `org_pip`，克隆任务入队到原队列），这样 Fileserver 上的检查点和图表仍挂在未改动的父任务上；`always_clone` 总是克隆；`reset` 沿用轻量的停止-重置-重新入队路径。已恢复的任务 id 会在 `state.recovered_orphans` 中保留 24 小时，使重复的 tick 在 scaler 重启之间保持幂等。

## 非阻塞的按通道启动（v0.5.1）

`async_spin_up` 默认为 `true`。scaler 每条通道最多启动一个 daemon 分配线程，并在其进行期间预留一个 worker 槽位，因此缓慢的 GPU 分配不会拖慢独立的 TPU 通道、缩容、孤儿恢复或遥测。后台线程只调用 `spin_up_worker` 并发布不可变结果；主对账线程在之后的 tick 收割这些结果时，再应用会话元数据、启动记录和通道退避。驱动元数据按会话保存在锁之下，以防止跨通道串扰。

`--once` 明确使用同步分配，使一次性调用在退出前完成。关停时会停止 keepalive 线程，但不会等待或杀掉进行中的 Colab 分配；下次启动会对账由此产生的任何会话。

## 日志转发与创建后的孤儿清理（v0.5.1）

启用 `monitor_forward_logs`（默认开启）后，一个有界的线程安全处理器会缓冲已脱敏的警告、错误和关键生命周期事件。每次对账 tick 将它们作为 ClearML 日志事件刷写到长期存在的 `DevOps / Colab Pool Monitor` 任务，包括因会话列表瞬时错误而中止的 tick。嘈杂的 tick 消息和监控自身的日志会被排除，以防形成反馈回路。关停时刷写待处理记录并卸载该处理器。

若 `colab new` 在端点已分配之后、CLI 持久化其名称之前失败，driver 会对比调用前后的端点 ID。它只停止恰好新生成名称的会话，或只取消分配一个全新的、未命名且档位与请求完全一致的 `[?]` 端点。既有的端点、其他名称和其他加速器档位绝不会被触碰。清理错误会被记录，但不会掩盖最初的分配失败。

## 创建超时与延迟的孤儿监视（v0.5.2）

`create_request_timeout_seconds` 默认为 300 秒，在运维者未显式设置时提供 `COLAB_CLI_REQUEST_TIMEOUT`。分配超时消息走常规的多档位回退路径。创建失败且没有立即可见的孤儿之后，`orphan_cleanup_delay_seconds` 会维持一个短期的端点监视（默认 60 秒）。每次常规对账 tick 复用其会话快照，清理迟到的、名称完全匹配或未命名 `[?]` 且档位符合请求的孤儿。同档位的进行中分配会暂停该监视；清理失败会重试直到过期，并发注册的监视也会保留。不引入额外的会话轮询、休眠或线程。

## 多账号池（v0.6.0）

`colab.accounts` 配置额外的 Google 账号。每个条目成为一个 `_AccountSlot`，持有自己的 `ColabCLI`（ADC 文件通过 `GOOGLE_APPLICATION_CREDENTIALS` 指定，隔离的 CLI 会话存储通过 `--config` 指定）。队列需求和 `max_workers` 仍由单个 `ColabPoolScaler` 掌管，因此各账号之间绝不会竞争着重复启动；driver 只负责选择由哪个账号来服务一次分配。

每个档位的分配顺序来自 `account_selection_policy`。某账号在该档位的 `create_session` 失败后，会被冷却 `account_tier_cooldown_seconds`，这使它排到新账号之后，但仍作为最后的兜底。driver 会跳过以下账号：余额低于 `min_cu_balance`（昂贵档位则为 `high_tier_min_cu_balance`）、已达到单账号 L4 或 TPU 上限、或会话列举失败。在多账号模式下，一个账号的瞬时错误会转到下一个账号；在单账号模式下仍会中止本次尝试。会话在引导之前就绑定到其账号，`spin_down_worker`、keepalive、`_verify_stopped` 和孤儿清理都通过该绑定解析出 CLI。延迟的孤儿监视只对注册它的账号所报告的会话生效。

`list_all_sessions()` 在任一账号无法列举时抛出异常，因此失败的账号绝不会被误认为空账号。用量跨账号求和得到池级余额，同时也按账号报告（监控任务中的 `acct:<name>` 序列）。低余额保护只在没有任何账号付得起时才阻止多账号池。会话到账号的绑定持久化在状态文件中，并在重启时恢复。没有 `colab.accounts` 时，driver 恰好运行一个 `default` 槽位，沿用之前的代码路径。

## 幽灵 worker 恢复与 CLI（v0.7.0）

孤儿恢复由一个例程运行，有两个入口。关停竞态路径处理最后出现在 scaler 刚停止的 worker 上的任务；只要 ClearML 仍把该 worker 列为在线，恢复就会推迟，因为正在终止的 VM 内的 agent 可能再轮询一次队列，把刚入队的任务卡住。幽灵路径扫描绑定到某个托管 worker 的 `in_progress` 任务，而该 worker 既不在 `colab sessions` 中也不在 ClearML 中，为每个任务启动一个宽限计时器，并在 `ghost_worker_grace_seconds` 过去后恢复它。外部 worker 和存活的托管 worker 绝不会被触碰。每次恢复都记在任务的谱系上，达到 `max_orphan_recoveries` 的谱系会被放过，并给出 `ORPHAN_RECOVERY_CAP_REACHED` 警告。幽灵扫描在 tick 末尾运行，最多每 30 秒一次，并且绝不在已经于某次停止之后查询过的 tick 中运行，因为在停止之前取得的结果可能漏掉那最后一次出队。

命令行接受子命令 `run`、`auth login`、`init-queues`、`doctor` 和 `status`。仅带参数的调用被解析为 `run`，因此既有部署不受影响。`auth login` 自行执行 OAuth2 PKCE 流程，并从 `google-colab-cli` 的安装中读取 OAuth 客户端；`doctor` 和 `status` 只读取状态。

## 模块拆分、指标与告警（v0.8.0）

`ColabPoolScaler` 保留 tick 和分配决策；其余全部放在它继承的模块里。`state.py` 存放 `ScalerState`，即会话、启动、迁移和已恢复孤儿的持久化记录。`recovery.py` 存放关停竞态和幽灵 worker 恢复，`upgrade.py` 存放档位升级迁移的状态机，`spinup.py` 存放非阻塞按通道启动的簿记。`usage.py` 合并各账号的计算单元读数，并在任一已启用账号的读数缺失时拒绝发布总量。`common.py` 存放 `ScalerAction` 以及这些模块共用的小型辅助函数。`scaler.py` 重新导出旧名称，因此既有的导入仍然可用。`ColabDriver` 也按同样方式拆分：`bootstrap.py` 渲染 `clearml.conf` 和引导脚本，`orphan_watch.py` 负责延迟的孤儿清扫。每个 mixin 都把 `self` 标注为具体类，且自身不声明任何内容，因此这些方法只在 scaler 或 driver 实例上运行。

`observability.py` 基于标准库运行一个 `ThreadingHTTPServer`。`MetricsStore` 在同一把锁下保存上一次 tick 的快照和累计计数器；tick 在每次遍历之后（包括被中止的遍历，它们只翻转健康标志）向其发布。在启动宽限期内，以及 ClearML 可达且上一次 tick 距今不超过 `health_stale_seconds` 时，`/healthz` 返回 `200`。`/metrics` 渲染 Prometheus 文本格式，并对标签值进行转义。没有任何数据是从 ClearML 抓取的：每个数字都来自 tick 已经取回的内容。

`webhooks.py` 转发一个 tick 所产生的结果。`WebhookAlerter` 为每个 `(event, subject)` 保留一个时间戳，按配置的格式构造载荷，并用 `urllib` 发送。它绝不会向对账循环抛出异常：投递失败只记为警告，其消息已经过 `redact` 处理。webhook URL 被登记为密钥，每条日志只显示其 origin。

keepalive 现在按错误文本对断连进行分类。会话首次出现的瞬时失败记为警告，后续的记为 debug，会话恢复则记为 info。

## 旗舰文档与示例（v0.9.0）

README 是一个落地页：价值主张、徽章、架构图、对比表、五分钟快速入门，以及每项能力一个代码片段并链接到完整指南。深入内容已迁至 `docs/` 下的 MkDocs Material 站点，由 `.github/workflows/docs.yml` 发布到 GitHub Pages，前提是仓库变量 `ENABLE_GITHUB_PAGES` 为 `true`。在此之前，该工作流只运行 `mkdocs build --strict`，以保持 `main` 为绿色状态。

`docs/reference/configuration.md` 不是手写的：`scripts/gen_config_docs.py` 从 dataclass 渲染出每个 YAML 键、类型、默认值和 `COLAB_SCALER_*` 覆盖项，当该页面与 `config.py` 不一致时 `tests/test_docs.py` 会失败。同一个测试还会用 `ast` 解析每个 `examples/**/*.py`，并把每个 `docs/assets/*.svg` 当作 XML 解析。

`docs/assets/` 中的两张图是手工构建的 SVG，不含外部字体或链接，每张都小于 30 KB。终端卡片展示 `doctor` 和 `status`，其中的主机名已做清洗；仪表盘卡片展示余额轨迹、worker GPU 利用率和功耗，以及带标注的升级过渡，这些由监控任务和 `/metrics` 暴露。

`examples/` 包含四个可运行的目录，使用与源码相同的 `ruff` 配置做 lint。`quickstart_gpu` 提交一个 `migratable` 任务，其训练循环会恢复父任务的检查点；`tpu_v5e_torch` 在 Colab TPU v5e 上以进程内方式训练，因为导入 `torch` 会取得芯片的独占锁；`cloud_driver_plugin` 根据 scaler 配置构建 `ColabDriver`，并演示前缀保护；`docker-compose-stack` 是带 Prometheus、多账号配置和 Cloudflare Tunnel ingress 的 sidecar。
