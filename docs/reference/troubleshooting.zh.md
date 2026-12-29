# 故障排查

## `colab new` 返回 HTTP 412

`412` 表示分配被拒：该账号当前没有可用的匹配 runtime。scaler 把它当作普通的分配失败处理：该账号和档位冷却 120 秒，然后按策略顺序尝试下一个账号，再尝试该队列所属 pool 的下一个档位。

- 用 `clearml-colab-autoscaler status` 确认：该账号的会话数可能已达 `tier_limits`、`max_account_gpu` 或 `max_account_tpu` 的上限。
- 增加账号，或降低单账号上限。
- 如果所有账号都拒绝，该 tick 会为队列记录 `SPIN_UP_FAILED`，并在 `max_alloc_backoff_seconds` 后重试。

## 分配时出现 HTTP 502

Colab 前端网关返回 `502 Bad Gateway`，生产环境中有两种已知原因：

1. **首次使用的 Colab 账号还没接受服务条款。** 在该账号首次分配 runtime 之前，先用它在浏览器中打开一次 `https://colab.research.google.com/`。`auth login` 会打印这一提醒。
2. **后端 TPU 容量在约 240 秒时超时。** GPU 档位通常几秒内就能分配，而 TPU 资源池可能在网关处超时：`V6E1` 普遍如此，`V5E1` 在美国高峰时段也会出现。

    - 优先把 `V5E1` 作为主力 TPU 档位。
    - 如果 502 持续出现，用一次快速的 GPU 分配确认账号已激活（手动分配，或用 `colab new` 分配一次 `T4`），并把 `create_request_timeout_seconds` 保持为 300，让超时由 scaler 这一侧判定，而不是卡在网关。

与 412 和 503 一样，502 属于分配失败：该账号和档位进入冷却，随后尝试下一个账号或档位。

## HTTP 503 与 `TooManyAssignmentsError`

处理方式与 412 相同。scaler 会设置 `COLAB_CLI_ASSIGN_RETRIES=0`，让 CLI 立即返回，而不是在 `colab new` 内部重试；重试顺序由 scaler 决定。`502`、`504`、`429`、`Allocation refused`、`QUOTA_DENIED` 和 `DENYLISTED` 走同一条路径。

## TPU 冷启动超时 { #cold-tpu-timeouts }

冷启动的 `V5E1` 或 `V6E1` 分配可能需要几分钟，超过 CLI 默认的 HTTP 超时。

- `colab.create_request_timeout_seconds`（默认 300）会导出为 `COLAB_CLI_REQUEST_TIMEOUT`。不要给 `colab new` 套更短的进程超时。
- 请求超时后，会话可能其实已经在 Google 侧创建成功。scaler 会在 `scaler.orphan_cleanup_delay_seconds`（默认 60）内持续监视新的 `[?]` 端点，一旦出现就取消分配；已有完整名称的残留会话则会被停止。扫描在每个 tick 末尾执行，有分配正在进行时跳过。
- 几个 tick 之后，仍以你的前缀出现在 `colab sessions` 中的残留会话可以手动停止；前缀保护只针对**不**以 `colab.session_prefix` 开头的会话。

## Cloudflare Tunnel 的 100 MB 请求限制 { #cloudflare-tunnel-100-mb-request-limit }

Cloudflare 免费套餐把单个**请求体**限制为 100 MB。这个限制针对**上传**：Colab VM 经隧道向 `worker_files_server` 推送大于 100 MB 的单个 artifact 或 checkpoint 时，会收到 `413 Payload Too Large`。下载不受影响。

- 把每个上传文件控制在 100 MB 以下，或者把大 artifact 拆成多个文件。
- 把 ClearML 的 `output_uri` 设为 S3、R2 或 GCS 地址，让 artifact 和模型直接上传到对象存储，不经过隧道。
- 升级到付费套餐以提高限制，或者换一个反向代理对外提供文件服务。见[快速上手](../getting-started/quickstart.md#2-public-worker-urls)。

另外，想加快数据集加载可以用带缓存的并行分片下载（`data_cache.enable_prefetch`、`data_cache.connections`）：它能加速大数据集的获取，但绕不过上传限制。

## 停止后出现僵尸出队

scaler 停止会话时，正在终止的 VM 内的 agent 可能最后再轮询一次队列，领走一个刚重新入队的任务，而这个任务会随 VM 一起消失。

- scaler 会记住已停止的 worker 90 秒；在这个窗口内，只要 ClearML 仍把该 worker 列为在线（最长 60 秒），就暂缓恢复该 worker 的任务。
- 被即将退出的 agent 领走的任务会被识别为同一任务链路上的第二次恢复，并再次克隆。
- 如果你在日志中看到 `ORPHAN_RECOVERY_DEFERRED`，说明该机制在正常工作。

## 幽灵 worker 清理

绑定在某个托管 worker 上的任务，如果该 worker 在 `colab sessions` 和 ClearML 中都已消失，就成了幽灵任务。经过 `scaler.ghost_worker_grace_seconds`（默认 120）后，任务会被恢复：已有 artifact 或迭代记录的进行克隆（`clone_if_progress`），否则重置。

- 同一任务链路上的恢复在达到 `scaler.max_orphan_recoveries`（默认 3）时停止，并记录 `ORPHAN_RECOVERY_CAP_REACHED`。可以提高上限，或者解决根因（被驱逐、内存不足、24 小时运行时长上限）。
- 清理最多每 30 秒运行一次；如果本次 tick 在停止会话之后已经查询过 ClearML，则跳过。
- 外部 worker 和存活的托管 worker 不会被动到。

## Keepalive websocket 断连

轮换的 kernel 心跳通过 websocket 连接 Jupyter 服务器，而在 Colab VM 上这个连接偶尔会断开。这属于正常现象。

- 短暂断连（`connection lost`、`connection reset`、`websocket`、`timed out` 等）每个会话只记录**一次**警告；重复出现时降为 debug，恢复时记录一条 info。
- 只有连续错过 `keepalive.max_consecutive_misses`（默认 2）次心跳，会话才被视为丢失，随后会被停止，其任务被恢复。
- 如果同一会话反复恢复，说明 VM 不稳定；可以降低 `keepalive.rotate_seconds`，或者检查该账号的状态。

## `/healthz` 返回 503

- `clearml_ok` 为 false：scaler 在上一个 tick 无法访问 ClearML API。检查 `api_server` 主机和凭据。
- 上一个 tick 距今已超过 `health_stale_seconds`：某个 tick 卡住了，或者进程过载。排查是否有缓慢的 `colab` 调用，或者一直超时的 webhook；后者受 `webhook_timeout_seconds` 约束。
- 刚启动后的头 `health_stale_seconds` 属于宽限期。

## `doctor` 对 Worker 公网访问地址发出警告

`worker_*_server` 的主机看起来是内网地址（`apiserver`、私有 IP、`.local` 名称）时，`doctor` 会报 WARN：Colab VM 在公网上，访问不到。请把它指向公网代理；见[快速上手](../getting-started/quickstart.md#2-public-worker-urls)。

## 未知配置键

`unknown config key <name>` 表示 YAML 中有 scaler 不认识的键。这类键会被拒绝而不是忽略，所以拼写错误不会悄悄关掉某项安全机制。完整列表见[配置参考](configuration.md)。
