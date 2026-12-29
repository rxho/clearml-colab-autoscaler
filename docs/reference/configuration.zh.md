# 配置参考

`clearml:`、`colab:`、`pools:`、`scaler:`、`data_cache:`、`keepalive:` 与 `bootstrap:`
下的全部配置项。
未知 key 会被拒绝。本页由 `scripts/gen_config_docs.py` 从
`src/clearml_colab_autoscaler/config.py` 生成，二者不一致时单测会失败。

## 环境变量覆盖

每个字段都可以用大写的 `COLAB_SCALER_<FIELD>` 设置，例如
`COLAB_SCALER_MIN_CU_BALANCE=20`。列表和映射使用 JSON（`COLAB_SCALER_ACCOUNTS`、
`COLAB_SCALER_POOLS`、`COLAB_SCALER_TIER_MIN_CU_BALANCE`），
普通列表也接受逗号分隔的字符串。
环境变量的值始终优先于 YAML 文件。

`colab.accounts` 同样可用 JSON 设置：`[{'name': 'primary', 'credentials_file': '/etc/colab/primary.json'}]`。

## `clearml`

| 字段 | 类型 | 默认值 | 环境变量 | 说明 |
| --- | --- | --- | --- | --- |
| `api_server` | str | `'http://apiserver:8008'` | `COLAB_SCALER_API_SERVER` 或 `CLEARML_API_HOST` | scaler 直连的 ClearML API 地址（内网）。 |
| `web_server` | str | `'http://webserver:8080'` | `COLAB_SCALER_WEB_SERVER` 或 `CLEARML_WEB_HOST` | scaler 直连的 ClearML Web 地址。 |
| `files_server` | str | `'http://fileserver:8081'` | `COLAB_SCALER_FILES_SERVER` 或 `CLEARML_FILES_HOST` | scaler 直连的 ClearML 文件服务地址。 |
| `worker_api_server` | str | `''` | `COLAB_SCALER_WORKER_API_SERVER` | 下发给 Colab VM 的公网 API 地址；留空则用 `api_server`。 |
| `worker_web_server` | str | `''` | `COLAB_SCALER_WORKER_WEB_SERVER` | 下发给 Colab VM 的公网 Web 地址；留空则用 `web_server`。 |
| `worker_files_server` | str | `''` | `COLAB_SCALER_WORKER_FILES_SERVER` | 下发给 Colab VM 的公网文件地址；留空则用 `files_server`。 |
| `access_key` | str | `''` | `COLAB_SCALER_ACCESS_KEY` 或 `CLEARML_API_ACCESS_KEY` | ClearML API access key，建议通过环境变量注入。 |
| `secret_key` | str | `''` | `COLAB_SCALER_SECRET_KEY` 或 `CLEARML_API_SECRET_KEY` | ClearML API secret key，建议通过环境变量注入。 |
| `auth_token` | str | `''` | `COLAB_SCALER_AUTH_TOKEN` 或 `CLEARML_AUTH_TOKEN` | ClearML auth token，设置后替代 access/secret key。 |
| `git_user` | str | `''` | `COLAB_SCALER_GIT_USER` | 写入 VM `clearml.conf` 的 Git 用户名。 |
| `git_pass` | str | `''` | `COLAB_SCALER_GIT_PASS` | 写入 VM `clearml.conf` 的 Git 密码。 |
| `extra_clearml_conf` | str | `''` | `COLAB_SCALER_EXTRA_CLEARML_CONF` | 原样追加到 VM `/root/clearml.conf` 末尾的内容。 |
| `workers_prefix` | str | `'cml-colab'` | `COLAB_SCALER_WORKERS_PREFIX` | scaler 托管的 ClearML worker id 前缀。 |
| `docker_image` | str | `''` | `COLAB_SCALER_DOCKER_IMAGE` | 传给 `clearml-agent` 的 Docker 镜像；留空用 agent 默认值。 |
| `tags` | str | `''` | `COLAB_SCALER_TAGS` | Colab agent 接受的任务标签，逗号分隔。 |

## `colab`

| 字段 | 类型 | 默认值 | 环境变量 | 说明 |
| --- | --- | --- | --- | --- |
| `bin` | str | `'colab'` | `COLAB_SCALER_COLAB_BIN` | `google-colab-cli` 可执行文件。 |
| `colab_bin` | str | `'colab'` | `COLAB_SCALER_COLAB_BIN` | `bin` 的兼容别名。 |
| `auth_mode` | str | `'adc'` | `COLAB_SCALER_AUTH_MODE` | 以 `colab --auth=<mode>` 传入的认证方式。 |
| `accounts` | list[account] | `[]` | `COLAB_SCALER_ACCOUNTS` | 可选的账号列表；省略即单账号模式。见下文。 |
| `session_prefix` | str | `'cml-colab-'` | `COLAB_SCALER_SESSION_PREFIX` | 会话名前缀，`spin_down` 拒绝停止其他前缀的会话。 |
| `resource_name` | str | `'gpu'` | `COLAB_SCALER_RESOURCE_NAME` | GPU 档位在 worker id 中的资源标签。 |
| `tier_limits` | dict[str, int] | `{}` | `COLAB_SCALER_TIER_LIMITS` | 单账号各档位的会话上限，按该档位全部活跃会话计数。 |
| `high_mem_tiers` | list[str] 或逗号分隔的字符串 | `[]` | `COLAB_SCALER_HIGH_MEM_TIERS` | 需要加 `--high-mem` 的 GPU 档位；TPU 档位从不添加。 |
| `max_account_gpu` | int | None | `None` | `COLAB_SCALER_MAX_ACCOUNT_GPU` | 单账号 GPU 会话总上限，包含非托管会话；`None` 表示不限。 |
| `tpu_resource_name` | str | `'tpu'` | `COLAB_SCALER_TPU_RESOURCE_NAME` | TPU 档位在 worker id 中的资源标签。 |
| `max_account_tpu` | int | None | `1` | `COLAB_SCALER_MAX_ACCOUNT_TPU` | 单账号 TPU 会话总上限，包含非托管会话；`None` 表示不限。 |
| `create_request_timeout_seconds` | float | `300.0` | `COLAB_SCALER_CREATE_REQUEST_TIMEOUT_SECONDS` 或 `CLEARML_COLAB_CREATE_REQUEST_TIMEOUT` | `colab new` 的超时；冷启动 TPU 很慢。 |
| `extra_vm_bash_script` | str | `''` | `COLAB_SCALER_EXTRA_VM_BASH_SCRIPT` | 追加到 bootstrap 脚本末尾的 bash 片段。 |

### `colab.accounts` 条目

| 字段 | 类型与默认值 | 说明 |
| --- | --- | --- |
| `name` | `str` | 账号名，须匹配 `[A-Za-z0-9][A-Za-z0-9._-]{0,31}`，必填。 |
| `credentials_file` | `str = ""` | 该账号的 ADC JSON，导出为 `GOOGLE_APPLICATION_CREDENTIALS`。 |
| `config_path` | `str = ""` | CLI 会话存储，默认在 `state_dir/accounts/<name>/` 下。 |
| `auth_mode` | `str = ""` | 账号级认证方式；留空则沿用 `colab.auth_mode`。 |
| `tier_limits` | `dict[str, int] = {}` | 叠加在 `colab.tier_limits` 之上的账号级档位上限。 |
| `max_gpu` | `int | None = None` | 账号级 GPU 总上限；`None` 表示用 `max_account_gpu`。 |
| `max_tpu` | `int | None = None` | 账号级 TPU 总上限；`None` 表示用 `max_account_tpu`。 |
| `priority` | `int = 0` | `priority` 策略下数值越小越优先。 |
| `enabled` | `bool = True` | 设为 false 的账号会被跳过。 |

## `pools`

一个 pool 把一组队列和它们可申请的 Colab 档位绑在一起。省略时只有一个
`default` pool：队列 `default`，档位 `L4`、`T4`。pool 按声明顺序服务，
队列属于且仅属于一个 pool，每个 pool 只用一种加速器（GPU 或 TPU）。
`extra_queues` 让高档位 pool 的 worker 在空闲时顺带消费同类型的其他队列。

| 字段 | 类型 | 默认值 | 环境变量 | 说明 |
| --- | --- | --- | --- | --- |
| `pools` | list[pool] | `[{'name': 'default', 'queues': ['default'], 'tiers': ['L4', 'T4']}]` | `COLAB_SCALER_POOLS` | 队列与其档位的分组，按声明顺序服务。见下文。 |

### `pools` 条目

| 字段 | 类型与默认值 | 说明 |
| --- | --- | --- |
| `name` | `str` | 唯一、非空，不含 `:` 或 `/`，必填。 |
| `queues` | `list[str]` | 该 pool 拥有的 ClearML 队列，按优先级排列，必填；一个队列只属于一个 pool。 |
| `tiers` | `list[str]` | 依次尝试的 Colab 档位，必填；GPU 与 TPU 档位不能同属一个 pool。 |
| `extra_queues` | `list[str] = []` | 同一加速器类型下，该 pool 的 worker 顺带消费的其他队列。 |
| `max_workers` | `int | None = None` | 该 pool 的会话上限；`None` 表示只受全局上限约束。 |
| `idle_timeout_minutes` | `float | None = None` | `None` 用 `scaler.idle_timeout_minutes`；`0` 表示该 pool 的 worker 常驻。 |
| `min_cu_balance` | `float | None = None` | 该 pool 的余额下限；全局、pool、档位三者取最严。 |

## `scaler`

| 字段 | 类型 | 默认值 | 环境变量 | 说明 |
| --- | --- | --- | --- | --- |
| `max_workers` | int | `2` | `COLAB_SCALER_MAX_WORKERS` | 托管会话加启动中会话的上限；外部 worker 不计入。 |
| `high_priority_queues` | list[str] 或逗号分隔的字符串 | `[]` | `COLAB_SCALER_HIGH_PRIORITY_QUEUES` | 可触发抢占的队列；其中的任务永不被抢占。 |
| `preemptible_queues` | list[str] 或逗号分隔的字符串 | `[]` | `COLAB_SCALER_PREEMPTIBLE_QUEUES` | 其中带标签的任务可被抢占的队列。 |
| `preemptible_tag` | str | `'preemptible'` | `COLAB_SCALER_PREEMPTIBLE_TAG` | 标记任务可被抢占的标签。 |
| `enable_preemption` | bool | `False` | `COLAB_SCALER_ENABLE_PREEMPTION` | 启用抢占，默认关闭，还需任务带标签。 |
| `preemption_wait_seconds` | float | `120.0` | `COLAB_SCALER_PREEMPTION_WAIT_SECONDS` | 被抢占的任务可自行结束的时间，超时才 reset。 |
| `free_worker_grace_seconds` | float | `60.0` | `COLAB_SCALER_FREE_WORKER_GRACE_SECONDS` | 等待空闲外部 worker 的时间，超时才付费开 VM。 |
| `min_queue_wait_seconds` | float | `15.0` | `COLAB_SCALER_MIN_QUEUE_WAIT_SECONDS` | 任务排队多久之后才允许新建 VM。 |
| `worker_online_timeout_seconds` | float | `120.0` | `COLAB_SCALER_WORKER_ONLINE_TIMEOUT_SECONDS` | 最近上报在此时间内的 worker 视为在线。 |
| `boot_grace_seconds` | float | `300.0` | `COLAB_SCALER_BOOT_GRACE_SECONDS` | 启动中的会话超过该时长仍未就绪即判为失败。 |
| `spin_up_cooldown_seconds` | float | `30.0` | `COLAB_SCALER_SPIN_UP_COOLDOWN_SECONDS` | 同一 lane 两次 spin-up 的最小间隔。 |
| `max_alloc_backoff_seconds` | float | `120.0` | `COLAB_SCALER_MAX_ALLOC_BACKOFF_SECONDS` | 分配失败后的退避上限，避免阻塞其他 lane。 |
| `idle_timeout_minutes` | float | `15.0` | `COLAB_SCALER_IDLE_TIMEOUT_MINUTES` | 空闲 worker 多久后停止；pool 可单独覆盖。 |
| `tier_min_cu_balance` | mapping[str, float] | `{}` | `COLAB_SCALER_TIER_MIN_CU_BALANCE` | 按档位的余额下限；全局、pool、档位三者取最严。 |
| `enable_gpu_upgrade` | bool | `False` | `COLAB_SCALER_ENABLE_GPU_UPGRADE` | 启用「先申请、后切换」的在线 GPU 升配。 |
| `upgrade_queue` | str | `'gpu-upgrade'` | `COLAB_SCALER_UPGRADE_QUEUE` | 升配后的克隆任务入队的队列。 |
| `upgrade_tag` | str | `'migratable'` | `COLAB_SCALER_UPGRADE_TAG` | 带此标签的运行中任务才允许升配。 |
| `upgrade_from_tiers` | list[str] 或逗号分隔的字符串 | `['T4']` | `COLAB_SCALER_UPGRADE_FROM_TIERS` | 任务从哪些档位升配。 |
| `upgrade_to_tiers` | list[str] 或逗号分隔的字符串 | `['L4']` | `COLAB_SCALER_UPGRADE_TO_TIERS` | 任务升配到哪些档位。 |
| `upgrade_probe_interval_seconds` | float | `900.0` | `COLAB_SCALER_UPGRADE_PROBE_INTERVAL_SECONDS` | 两次升配探测之间的间隔。 |
| `upgrade_min_runtime_seconds` | float | `120.0` | `COLAB_SCALER_UPGRADE_MIN_RUNTIME_SECONDS` | 任务至少运行多久后才参与升配探测。 |
| `upgrade_stop_grace_seconds` | float | `240.0` | `COLAB_SCALER_UPGRADE_STOP_GRACE_SECONDS` | 等待源任务停止并释放 worker 的时间。 |
| `upgrade_verify_seconds` | float | `30.0` | `COLAB_SCALER_UPGRADE_VERIFY_SECONDS` | 等待克隆任务开始迭代后再释放源会话。 |
| `max_worker_age_hours` | float | `15.0` | `COLAB_SCALER_MAX_WORKER_AGE_HOURS` | 托管 worker 的老化时间，空闲后即停止。 |
| `poll_interval_seconds` | float | `15.0` | `COLAB_SCALER_POLL_INTERVAL_SECONDS` | 两次 reconcile tick 的间隔秒数。 |
| `enable_monitor` | bool | `True` | `COLAB_SCALER_ENABLE_MONITOR` | 启用 ClearML 算力池监控任务。 |
| `monitor_interval_seconds` | float | `300.0` | `COLAB_SCALER_MONITOR_INTERVAL_SECONDS` | 两次监控上报之间的间隔。 |
| `monitor_project` | str | `'DevOps'` | `COLAB_SCALER_MONITOR_PROJECT` | 监控任务所在的 ClearML 项目。 |
| `monitor_task_name` | str | `'Colab Pool Monitor'` | `COLAB_SCALER_MONITOR_TASK_NAME` | 监控任务名称。 |
| `min_cu_balance` | float | `0.0` | `COLAB_SCALER_MIN_CU_BALANCE` | 总余额低于该值时不再新建 VM，`0` 表示关闭。 |
| `warm_idle_alert_minutes` | float | `15.0` | `COLAB_SCALER_WARM_IDLE_ALERT_MINUTES` | 常驻 GPU 空闲超过该时长且队列有任务时告警。 |
| `underutil_gpu_pct` | float | `40.0` | `COLAB_SCALER_UNDERUTIL_GPU_PCT` | `GPU_UNDERUTILIZED` 的利用率阈值。 |
| `underutil_power_pct` | float | `60.0` | `COLAB_SCALER_UNDERUTIL_POWER_PCT` | `GPU_UNDERUTILIZED` 的功耗阈值（占 TDP 的百分比）。 |
| `underutil_alert_minutes` | float | `15.0` | `COLAB_SCALER_UNDERUTIL_ALERT_MINUTES` | 同时低于两个阈值持续多久才告警。 |
| `tier_tdp_watts` | mapping[str, float] | `{'T4': 70.0, 'L4': 72.0, 'G4': 300.0, 'A100': 400.0, 'H100': 700.0}` | `COLAB_SCALER_TIER_TDP_WATTS` | 各 GPU 档位的 TDP，用于计算功耗占 TDP 的百分比。 |
| `tier_cu_per_hour` | mapping[str, float] | `{'T4': 1.32, 'L4': 2.73, 'G4': 12.35, 'A100': 12.0, 'H100': 18.0, 'V5E1': 3.43, 'V6E1': 6.0}` | `COLAB_SCALER_TIER_CU_PER_HOUR` | 各档位每小时的 CU 消耗，用于估算开销。 |
| `orphan_recovery_mode` | str | `'clone_if_progress'` | `COLAB_SCALER_ORPHAN_RECOVERY_MODE` | `clone_if_progress`、`always_clone` 或 `reset`。 |
| `async_spin_up` | bool | `True` | `COLAB_SCALER_ASYNC_SPIN_UP` | 各 lane 在后台线程中 spin-up；`--once` 仍为同步。 |
| `account_selection_policy` | str | `'highest_balance'` | `COLAB_SCALER_ACCOUNT_SELECTION_POLICY` | `highest_balance`、`priority` 或 `round_robin`。 |
| `orphan_cleanup_delay_seconds` | float | `60.0` | `COLAB_SCALER_ORPHAN_CLEANUP_DELAY_SECONDS` 或 `CLEARML_COLAB_ORPHAN_CLEANUP_DELAY_SECONDS` | 创建请求超时后继续观察 `[?]` 端点多久。 |
| `ghost_worker_grace_seconds` | float | `120.0` | `COLAB_SCALER_GHOST_WORKER_GRACE_SECONDS` | 托管 worker 消失后多久恢复其任务，`0` 表示关闭。 |
| `max_orphan_recoveries` | int | `3` | `COLAB_SCALER_MAX_ORPHAN_RECOVERIES` | 同一任务谱系最多恢复几次，超过即告警。 |
| `metrics_port` | int | `0` | `COLAB_SCALER_METRICS_PORT` | `/healthz` 与 `/metrics` 的 HTTP 端口，`0` 表示关闭。 |
| `metrics_bind` | str | `'127.0.0.1'` | `COLAB_SCALER_METRICS_BIND` | HTTP 服务监听的地址。 |
| `health_stale_seconds` | float | `120.0` | `COLAB_SCALER_HEALTH_STALE_SECONDS` | 上一次 tick 超过该时长后 `/healthz` 返回 503。 |
| `webhook_url` | str | `''` | `COLAB_SCALER_WEBHOOK_URL` | 告警 webhook 地址，属于凭据，日志中一律脱敏。 |
| `webhook_format` | str | `'generic'` | `COLAB_SCALER_WEBHOOK_FORMAT` | `generic`、`slack`、`discord` 或 `feishu`。 |
| `webhook_cooldown_seconds` | float | `1800.0` | `COLAB_SCALER_WEBHOOK_COOLDOWN_SECONDS` | 同一事件、同一对象两次告警之间的最小间隔。 |
| `webhook_timeout_seconds` | float | `10.0` | `COLAB_SCALER_WEBHOOK_TIMEOUT_SECONDS` | 单次 webhook 投递的 HTTP 超时。 |
| `monitor_forward_logs` | bool | `True` | `COLAB_SCALER_MONITOR_FORWARD_LOGS` | 把脱敏后的告警与生命周期事件转发到监控任务控制台。 |
| `state_dir` | str | `'/var/lib/clearml-colab-autoscaler'` | `COLAB_SCALER_STATE_DIR` | `state.json` 与各账号 CLI 会话存储所在的目录。 |

## `data_cache`

| 字段 | 类型 | 默认值 | 环境变量 | 说明 |
| --- | --- | --- | --- | --- |
| `enable_prefetch` | bool | `False` | `COLAB_SCALER_ENABLE_DATA_PREFETCH` | 在每台 VM 上启动 `clearml-colab-prefetch`。 |
| `cache_root` | str | `'/content/clearml_data_cache'` | `COLAB_SCALER_DATA_CACHE_ROOT` | worker 上的下载缓存根目录。 |
| `mount_root` | str | `'/data'` | `COLAB_SCALER_DATA_MOUNT_ROOT` | 数据集的挂载目录。 |
| `min_free_gb` | float | `25.0` | `COLAB_SCALER_DATA_MIN_FREE_GB` | 磁盘剩余空间下限（GiB），低于则停止下载。 |
| `min_free_pct` | float | `15.0` | `COLAB_SCALER_DATA_MIN_FREE_PCT` | 磁盘剩余空间下限（百分比）。 |
| `max_cache_gb` | float | `0.0` | `COLAB_SCALER_DATA_MAX_CACHE_GB` | 触发 LRU 淘汰的缓存上限，`0` 表示不限。 |
| `connections` | int | `16` | `COLAB_SCALER_DATA_DOWNLOAD_CONNECTIONS` | 单个下载的并发连接数。 |
| `poll_interval_seconds` | float | `15.0` | `COLAB_SCALER_DATA_PREFETCH_POLL_INTERVAL_SECONDS` | 预取守护进程的轮询间隔。 |
| `lookahead` | int | `3` | `COLAB_SCALER_DATA_PREFETCH_LOOKAHEAD` | 向前检查多少个排队任务的数据集。 |
| `package_spec` | str | `'git+https://github.com/rxho/clearml-colab-autoscaler.git'` | `COLAB_SCALER_DATA_PREFETCH_PACKAGE_SPEC` | worker 安装 `clearml-colab-prefetch` 所用的包来源。 |
| `install_aria2` | bool | `True` | `COLAB_SCALER_DATA_INSTALL_ARIA2` | 安装 `aria2` 以进行并行分片下载。 |
| `local_map` | mapping[str, str] | `{}` | `COLAB_SCALER_DATA_LOCAL_MAP` | 数据集 key 到已有目录的映射：直接软链，不下载。 |
| `local_search_dirs` | list[str] 或逗号分隔的字符串 | `[]` | `COLAB_SCALER_DATA_LOCAL_SEARCH_DIRS` | 按名称搜索已有数据集副本的目录。 |

## `keepalive`

| 字段 | 类型 | 默认值 | 环境变量 | 说明 |
| --- | --- | --- | --- | --- |
| `tick_seconds` | float | `20.0` | `COLAB_SCALER_KEEPALIVE_TICK_SECONDS` | 两次 kernel 心跳之间的间隔。 |
| `rotate_seconds` | float | `90.0` | `COLAB_SCALER_KEEPALIVE_ROTATE_SECONDS` | Jupyter kernel 多久轮换一次。 |
| `exec_timeout_seconds` | float | `140.0` | `COLAB_SCALER_KEEPALIVE_EXEC_TIMEOUT_SECONDS` | 单次心跳 exec 的超时，须大于 rotate 加 tick。 |
| `os_timeout_seconds` | float | `175.0` | `COLAB_SCALER_KEEPALIVE_OS_TIMEOUT_SECONDS` | 操作系统层超时，须大于 exec 超时。 |
| `max_consecutive_misses` | int | `2` | `COLAB_SCALER_KEEPALIVE_MAX_CONSECUTIVE_MISSES` | 连续漏掉几次心跳后会话视为失联。 |

## `bootstrap`

| 字段 | 类型 | 默认值 | 环境变量 | 说明 |
| --- | --- | --- | --- | --- |
| `exec_timeout_seconds` | float | `300.0` | `COLAB_SCALER_BOOTSTRAP_EXEC_TIMEOUT_SECONDS` | bootstrap 脚本本身的超时。 |
| `os_timeout_seconds` | float | `360.0` | `COLAB_SCALER_BOOTSTRAP_OS_TIMEOUT_SECONDS` | bootstrap 进程的超时，须大于 exec 超时。 |

