# 架构设计

`clearml-colab-autoscaler` 包含两部分：`ColabDriver` 是一个 ClearML
[`CloudDriver`](https://github.com/clearml/clearml)，通过 `google-colab-cli`
分配 Google Colab runtime；`ColabPoolScaler` 是一个 sidecar 进程，监听 ClearML
队列，按需启动和停止这些 runtime。worker id 遵循 ClearML 的格式：

```text
{workers_prefix}:{resource_name}:{tier}:{session_name}
cml-colab:gpu:L4:cml-colab-l4-a1b2c3
```

部署步骤见[快速上手](getting-started/quickstart.md)；每个子系统在
[使用指南](guides/index.md)下都有单独的页面。

## 拓扑

scaler 和 runtime 位于不同的网络，彼此从不直接通信，一切都经由 ClearML。

| 平面 | 位置 | 职责 |
| --- | --- | --- |
| 控制平面 | 局域网内与 ClearML 部署在一起的 sidecar | 从 ClearML API 读取队列和 worker，用 ADC 凭据调用 `google-colab-cli`，把状态保存在 `state_dir` |
| 数据平面 | 公网上的 Colab VM | 运行 `clearml-agent`，连接三个 `worker_*_server` 主机，把 artifact 上传到 files server |

控制平面访问的是局域网主机（`api_server`、`web_server`、
`files_server`）。VM 解析不了这些名称，所以引导脚本会把公网的
`worker_api_server`、`worker_web_server` 和 `worker_files_server` 写入 VM 的
`clearml.conf`。每一项留空时都回退到对应的局域网地址；
[快速上手](getting-started/quickstart.md)给出了它们的反向代理配置。

常驻 worker（带 GPU 的工作站，或 Colab 之外的任何 agent）使用同一批 ClearML
队列，不产生额外成本。scaler 在判断是否值得启动一个 Colab runtime 时会把它们
算进去，但从不管理它们。

## 一次 tick

`ColabPoolScaler.tick()` 每 `poll_interval_seconds` 运行一次，并返回本次执行的
动作。依次为：

1. **给 Colab 拍快照。** `driver.list_all_sessions()` 列出每个已配置账号的
   会话。临时的列举错误会中止本次 tick：不掌握全部会话的真实情况，scaler
   可能把仍在运行的会话缩掉。
2. **回收已完成的分配。** 已完成的后台分配被回收，`OrphanWatchMixin` 清理
   `colab new` 超时之后才迟迟出现的端点。每个存活的托管会话都会挂上一个
   keepalive 线程。
3. **给 ClearML 拍快照。** 从 API 读取 worker 和队列，按前缀匹配划分为
   托管的和外部的。查询失败会中止本次 tick，并在 `/healthz` 上把池标记为
   不健康。
4. **恢复孤儿任务。** `OrphanRecoveryMixin` 处理 worker 刚被停止的任务，
   以及绑定到已在 Colab 和 ClearML 中都消失的 worker 的任务。
5. **升级与缩容。** `UpgradeMixin` 推进进行中的 GPU 升级；空闲时长超过所在
   档位的超时或超过 `max_worker_age_hours` 的会话，在手头没有任务后被停止。
6. **满足需求。** 对每个有任务但没有空闲 worker 接管的队列，scaler 应用该
   通道的退避和 CU 余额熔断，然后通过 `AsyncSpinUpMixin` 发起一次分配。
   开启 `enable_preemption` 后，可抢占队列上带标签的任务可能被重置，为高
   优先级队列腾出 worker。
7. **清理幽灵任务。** 托管 worker 已消失的任务，在
   `ghost_worker_grace_seconds` 之后被恢复，最多每 30 秒一次。
8. **上报。** 每 `monitor_interval_seconds`，`UsageMixin` 汇总所有账号的 CU
   用量，监控任务发布图表和告警。
9. **发布。** `MetricsStore` 更新 `/healthz` 和 `/metrics`，webhook 告警器
   转发本次 tick 的事件。

每个指南详细讲解对应的步骤：[多账号算力池](guides/multi-account.md)讲
分配和故障转移，[GPU 无损升配](guides/gpu-upgrade.md)讲第 5 步，
[监控与告警](guides/observability.md)讲第 8、9 步。

## 安全不变量

- **前缀隔离。** `spin_down_worker` 拒绝任何不以 `session_prefix` 开头的
  会话 id。不是 scaler 创建的会话，比如手动打开的 notebook，永远不会被
  停止。
- **分配不用短超时。** `colab new` 以 `COLAB_CLI_ASSIGN_RETRIES=0` 和
  `create_request_timeout_seconds`（默认 300）运行，因为冷启动的 TPU 分配
  很慢。请求确实超时时，scaler 会继续盯着端点，等它出现后清理掉。
- **GPU 和 TPU 队列绝不混用。** 一个 pool 只用一种加速器；pool、`extra_queues`
  或升级路径同时包含两个家族时，`validate()` 会拒绝该配置。worker 的队列列表
  由所属 pool 生成，所以 T4 绝不会监听为更大 GPU 准备的队列。TPU runtime 以
  `clearml-agent --cpu-only` 加 `PJRT_DEVICE=TPU` 运行。
- **恢复保留产物。** 有迭代或产物的任务会被克隆，并沿用原来的 `org_pip`
  需求，而不是被重置。同一条任务链路上的恢复在
  `max_orphan_recoveries` 处停止。
- **统一的脱敏路径。** 子进程输出、转发的日志行和 webhook 消息都经过
  `redact()`。密钥和 webhook URL 在加载时登记。
- **部分用量不等于总量。** 某个账号的用量查询失败时，沿用它最近一次的
  读数；如果从来没有读数，就不发布合并余额，熔断和 `BALANCE_LOW` 也沿用
  最后一次已知的总量。
- **停止 scaler 不影响其他任何东西。** `SIGINT` 和 `SIGTERM` 结束
  keepalive 线程和 HTTP 服务；正在运行的 Colab 会话及其任务不受影响，
  下次启动时重新接管。

## 模块布局

```text
src/clearml_colab_autoscaler/
├── __init__.py          # 公开 API：declare_datasets、ensure_datasets、MigrationHelper
├── cli.py               # run、auth、init-queues、doctor、status
├── config.py            # ScalerConfig：YAML 加 COLAB_SCALER_* 覆盖
├── redact.py            # 密钥、token 和 webhook URL 脱敏
├── colab_cli.py         # google-colab-cli 封装和会话解析
├── auth.py              # 免装 gcloud 的 auth login
├── driver.py            # ColabDriver(CloudDriver)：分配、引导、停止
├── bootstrap.py         # clearml.conf 和引导脚本渲染
├── orphan_watch.py      # 延迟清理迟到的 [?] 端点
├── keepalive.py         # 轮换 Jupyter kernel 心跳
├── scaler.py            # ColabPoolScaler：tick
├── common.py            # ScalerAction 和共用辅助函数
├── state.py             # ScalerState，持久化到 state.json
├── usage.py             # 跨账号合并 CU 用量
├── spinup.py            # 按通道的后台分配
├── policy.py            # pool 容量、CU 下限、lane 退避与抢占
├── upgrade.py           # 先获取再升级的 GPU 升级状态机
├── recovery.py          # 孤儿和幽灵 worker 任务恢复
├── monitor.py           # ClearML 监控任务和诊断
├── observability.py     # /healthz 和 Prometheus /metrics
├── webhooks.py          # 按冷却去抖的告警转发
├── migration.py         # 升级用的任务侧检查点辅助
├── dataset_cache.py     # DatasetCache、declare_datasets、ensure_datasets
├── prefetch.py          # clearml-colab-prefetch daemon
└── doctor.py            # doctor 和 status 检查
```

`ColabPoolScaler` 和 `ColabDriver` 都由 mixin 组装而成，每个关注点一个
文件。mixin 把 `self` 标注为具体类，自身不持有状态，所以它们的方法只能在
scaler 或 driver 实例上运行。

| 目录 | 内容 |
| --- | --- |
| `scripts/` | `healthcheck.py`，镜像的 `HEALTHCHECK` 探针；`gen_config_docs.py`，从 `config.py` 生成配置参考 |
| `examples/` | 一个可迁移的训练任务、一个进程内 TPU 任务、直接使用 driver 的示例，以及一个带 Prometheus 的 Compose stack |
| `deploy/` | 可粘贴进 ClearML stack 的 Compose 服务定义 |
| `tests/` | 每个模块的单元测试。`google-colab-cli` 和 ClearML API 都是 mock 的，不会动任何真实会话 |

## 配置

所有设置都在一个 YAML 文件里，共七个部分：`clearml`、`colab`、`pools`、
`scaler`、`data_cache`、`keepalive` 和 `bootstrap`。pool 把一组队列和它们可申请的
Colab 档位绑在一起；不写 `pools:` 时只有一个 `default` pool，监听 `default` 队列，
档位为 `L4` 和 `T4`。未知键会被拒绝而不是
忽略，所以拼写错误不会悄悄关掉某项保护。每个字段都有
`COLAB_SCALER_<FIELD>` 环境变量覆盖，优先级高于文件。
[配置参考](reference/configuration.md)列出了每个键的类型和默认值。
