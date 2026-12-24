# CLI 参考

## `clearml-colab-autoscaler`

```text
clearml-colab-autoscaler [--version] {run,auth,init-queues,doctor,status} ...
```

只带 `run` 的参数调用 scaler，等价于 `run`：

```bash
clearml-colab-autoscaler --config config.yaml
clearml-colab-autoscaler run --config config.yaml
```

| 选项 | 含义 |
| --- | --- |
| `--version` | 打印 `clearml-colab-autoscaler <version>` 后退出 |

### `run`

持续调和资源池，直到被停止。这是默认命令。

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--config <file>` | 必填 | YAML 配置文件路径 |
| `--dry-run` | 关闭 | 只记录 `WOULD_*` 决策，绝不创建、停止或抢占；仍会查询 ClearML 和 `colab sessions` |
| `--once` | 关闭 | 只执行一个 tick 后退出；拉起操作同步进行 |
| `--poll-interval <seconds>` | 取 `poll_interval_seconds`，否则为 15 | 两个 tick 之间的间隔秒数 |

`/healthz` 与 `/metrics` 服务和 webhook 告警器，仅在未指定 `--once` 和 `--dry-run`、且设置了 `metrics_port` 时才会启动。

### `auth login`

通过 OAuth2 PKCE 流程生成标准的 `authorized_user` ADC 文件，全程不依赖 `gcloud`。

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--out <file>` | 必填 | 目标 ADC JSON 路径；以 `0600` 权限写入 |
| `--force` | 关闭 | 允许覆盖已有文件 |
| `--colab-bin <path>` | `colab` | 用于定位 OAuth 客户端配置的可执行文件 |
| `--oauth-config <file>` | 自动检测 | 显式指定 OAuth 客户端 JSON 路径 |
| `--code <code>` | 交互式 | 用于非交互场景的授权码 |
| `--no-verify` | 关闭 | 跳过登录后的 `colab usage` 检查 |

OAuth 客户端配置从 `google-colab-cli` 的安装中读取。本仓库不内嵌任何 client id 或 secret，也绝不会打印 token。

### `init-queues`

创建所有尚不存在的受监控队列。

| 选项 | 含义 |
| --- | --- |
| `--config <file>` | YAML 配置文件路径 |
| `--dry-run` | 为每个缺失的队列记录 `WOULD_CREATE` |

### `doctor`

预检，输出 PASS / WARN / FAIL 表格。

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--config <file>` | 必填 | YAML 配置文件路径 |
| `--json` | 关闭 | 以 JSON 形式输出检查结果 |
| `--timeout <seconds>` | 10 | 每项网络检查的超时时间 |

| 检查项 | 覆盖范围 |
| --- | --- |
| `config` | YAML 能解析并通过校验 |
| `state_dir` | 目录可写 |
| `colab_bin` | `colab` 可执行文件能正常运行 |
| `clearml_api`, `clearml_queues` | API 可达，且每个受监控队列都存在 |
| `worker_*_server` | 逐个检查是否可达；主机看起来是内网地址时记为 WARN，因为 Colab VM 无法访问 |
| 每个账号一项 | 用该账号的凭据执行 `colab usage` 和 `colab sessions` |

任一检查项为 FAIL 时退出码为 `1`，否则为 `0`。

### `status`

只读视图，展示账号、会话、worker 和积压任务。

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--config <file>` | 必填 | YAML 配置文件路径 |
| `--json` | 关闭 | 以 JSON 形式输出快照 |
| `--timeout <seconds>` | 10 | 每次网络调用的超时时间 |

分区：**账号**（余额、会话）、**会话**（托管与非托管、层级、状态、队列）、**Worker**（id、托管或外部、层级、`BUSY` / `IDLE` / `OFFLINE`）、**积压**。

## `clearml-colab-prefetch`

把队列中即将执行的任务所需的数据集预先拉取到本地缓存。当 `data_cache.enable_prefetch` 为 true 时由 worker 引导流程启动，也可以手动运行。

```text
clearml-colab-prefetch --queues gpu-low-p0 gpu-low-p1 --worker-id cml-colab:gpu:L4:cml-colab-l4-a1b2
```

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--queues <q> ...` | 无 | 队列，按优先级排列 |
| `--worker-id <id>` | 无 | 本 worker 的 ClearML worker id |
| `--config-file <file>` | 默认 conf | API 客户端使用的 ClearML conf |
| `--cache-root`, `--mount-root` | 环境变量，否则用默认值 | 覆盖 `CLEARML_DATA_CACHE_ROOT` / `CLEARML_DATA_MOUNT_ROOT` |
| `--min-free-gb`, `--min-free-pct` | 环境变量 | 磁盘水位线 |
| `--max-cache-gb` | 0 | 缓存大小上限；0 表示不限 |
| `--connections` | 环境变量 | 每次下载的并行连接数 |
| `--poll-interval <seconds>` | 15 | 两次轮询的间隔秒数 |
| `--lookahead <n>` | 3 | 向前检查多少个即将执行的任务 |
| `--local-map key=/path` | 无 | 可重复指定 |
| `--local-search-dir /path` | 无 | 可重复指定 |
| `--no-aria2` | 关闭 | 不使用 `aria2c` |
| `--once` | 关闭 | 只跑一轮后退出 |
| `--dry-run` | 关闭 | 只报告将要下载的内容 |
