# 多账号算力池

单个 scaler 统一调度所有已配置的 Google 账号，因此不会重复开机，某个账号余额耗尽也不会卡住队列。省略 `colab.accounts` 则保持单账号行为不变。

## 配置账号

```yaml
colab:
  accounts:
  tier_limits: {L4: 2}        # 对所有账号生效，账号可自行覆盖
  max_account_tpu: 1
  accounts:
    - name: primary
      credentials_file: /etc/colab/primary.json
      tier_limits: {L4: 3, A100: 1}
      max_gpu: 6              # 该账号任意 GPU 档位的会话总数，含非托管会话
      max_tpu: 1
      priority: 0
    - name: secondary
      credentials_file: /etc/colab/secondary.json
      tier_limits: {L4: 1}
      priority: 1
scaler:
  account_selection_policy: highest_balance
  min_cu_balance: 20
  tier_min_cu_balance: {G4: 100, A100: 100, H100: 150}
```

- `name` 必须匹配 `[A-Za-z0-9][A-Za-z0-9._-]{0,31}`。
- `credentials_file` 会作为该账号 CLI 调用的 `GOOGLE_APPLICATION_CREDENTIALS` 导出。两个启用的账号不能共用同一个凭据文件。
- `COLAB_SCALER_ACCOUNTS` 接受相同列表的 JSON 形式。

### 同目录挂载多个 JSON

将所有 ADC 文件挂载到同一目录下，并设为只读：

```text
/etc/colab/
├── primary.json
└── secondary.json
```

```yaml
volumes:
  - ./adc:/etc/colab:ro
```

### 会话存储相互隔离

启用的账号多于一个时，每个设置了 `credentials_file` 的账号都会拥有独立的 `google-colab-cli` 会话存储：

```text
<state_dir>/accounts/<name>/sessions.json
```

可在账号上设置 `config_path` 覆盖该路径。启用的账号同样不能共用会话存储，否则 `validate()` 会拒绝该配置。

## 选择账号：`account_selection_policy`

| 策略 | 顺序 |
| --- | --- |
| `highest_balance`（默认） | 计算单元最多者优先 |
| `priority` | `priority` 值最小者优先；相同时取活跃会话较少的账号，再按配置顺序 |
| `round_robin` | 在各账号间轮询 |

无论采用哪种策略，创建、bootstrap、keepalive、停止和孤儿清理始终发给该会话所属的账号。

## 成本熔断

- `min_cu_balance > 0`：低于下限的账号不再分配新运行时。当所有账号都低于下限时，不会创建任何运行时，并在该 tick 记录 `SKIP_LOW_BALANCE`。设为 `0` 则关闭熔断。
- `tier_min_cu_balance`：按档位设置余额下限。某个档位没有任何账号付得起时，它从该次分配的档位列表中剔除，便宜的档位照常服务。key 统一转为大写。
- `pools[].min_cu_balance`：只约束一个 pool 的下限。每个档位取全局、pool、档位三者中最严的一个。

## 单账号上限

| 配置 | 作用范围 |
| --- | --- |
| 账号上的 `tier_limits`，叠加在 `colab.tier_limits` 之上（默认无） | 该账号上该档位的所有活跃会话，包括 `manual-*` 等非托管会话 |
| 账号上的 `max_gpu`，否则取 `colab.max_account_gpu`（默认无） | 该账号上所有 GPU 会话，不分档位 |
| 账号上的 `max_tpu`，否则取 `colab.max_account_tpu`（默认 1） | 该账号上所有活跃的 TPU 会话 |

每个上限都按 CLI 列出的该账号全部会话计数，不只看 scaler 自己创建的那些。某个账号到达上限时，会按策略顺序尝试下一个账号，再尝试下一个档位；一个账号满员不会卡住整个 pool。实际并发数取决于 Colab 订阅档位和当时的可用容量，账号的 GPU 配额和 TPU 配额相互独立，因此一个 GPU 运行时和一个 TPU 运行时可以同时运行。

## 故障转移

`colab new` 失败信息中包含 HTTP `412`、`503`、`502`、`504`、`429`、`TooManyAssignmentsError`、`Allocation refused`、`QUOTA_DENIED` 或 `DENYLISTED` 时，视为分配失败。scaler 会：

1. 让该账号的该层级冷却 120 秒（驱动中的常量，不是 YAML 配置项），
2. 按策略顺序尝试下一个账号，
3. 尝试队列回退列表中的下一个层级，
4. 全部失败后为该队列记录 `SPIN_UP_FAILED`。

`G4` 分配失败不会让 `L4` 或 TPU 通道跟着冷却：每条通道独立退避，上限由 `max_alloc_backoff_seconds` 控制。

## 验证

```bash
clearml-colab-autoscaler doctor --config config.yaml   # 每个账号一行，附带余额
clearml-colab-autoscaler status --config config.yaml   # 各账号的会话
```

各账号的余额和消耗速率会以 `acct:<name>` 序列上报到监控任务，并以 `clearml_colab_balance_cu{account="<name>"}` 的形式出现在 `/metrics` 上。
