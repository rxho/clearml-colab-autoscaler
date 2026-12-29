# GPU 无损升配

启用 `enable_gpu_upgrade: true` 后，带有 `migratable` 标签、运行在 `T4` 上的任务会被迁移到 `L4`（或常驻 GPU），不丢 checkpoint 历史，也不调用 `tasks.reset`。

## 流程：先获取再迁移

1. **探测。** 每隔 `upgrade_probe_interval_seconds`（默认 900），且仅在运行满 `upgrade_min_runtime_seconds`（默认 120）之后，scaler 会查找在 `upgrade_from_tiers` worker 上运行、带有 `upgrade_tag` 标签的运行中任务。
2. **获取。** 先分配 `upgrade_to_tiers` 中的新运行时，*然后*才动源任务。没有可用容量时，scaler 什么也不做。
3. **停止源任务。** 停止源任务后，scaler 最多等待 `upgrade_stop_grace_seconds`（默认 240），让其 worker 释放该任务，以便最后一次 checkpoint 上传完成。
4. **克隆。** 任务是被克隆，而不是重置。克隆任务使用源任务原始的 pip 依赖（`requirements.org_pip`），而不是 agent 解析后的完整清单，因此新 agent 安装的是用户声明的版本。
5. **入队。** 克隆任务进入 `upgrade_queue`（默认 `gpu-upgrade`），只有 `L4` 监听该队列。
6. **验证。** scaler 最多等待 `upgrade_verify_seconds`（默认 30），直到克隆任务开始迭代，然后释放 `T4`。

父任务保留自己的图表、模型和 artifact，克隆任务会反向链接到它。

## 任务侧：`MigrationHelper`

```python
from clearml_colab_autoscaler import MigrationHelper

with MigrationHelper(task) as migration:  # registers the abort callback
    checkpoint, generation = migration.load_parent_checkpoint()
    ...
    migration.upload_checkpoint("ckpt/latest.pt")  # sets the artifact on the task
```

| 调用 | 作用 |
| --- | --- |
| `MigrationHelper(task, artifact_name="latest_checkpoint", r2_uri_env="CHECKPOINT_R2_URI", abort_timeout_seconds=180)` | 安装 `SIGTERM` / `SIGINT` 处理函数，并注册 ClearML 的中止回调 |
| `load_parent_checkpoint(dest_path=None)` | 返回最近祖先 checkpoint 的 `(path, generation)`，最多向上追溯 16 个父任务；找不到则回退到 `r2_uri_env` 指向的文件 |
| `derive_seed(base_seed)` | 按代次生成稳定的随机种子；第 0 代沿用基础种子 |
| `upload_checkpoint(path)` | 以 `wait_on_upload=True` 将 `path` 上传为 `artifact_name`。若此前收到过停止请求，同时释放中止回调 |
| `should_stop()` | 收到停止信号或中止请求后为 True；每一步都要检查 |
| `mark_checkpoint_done()` | checkpoint 改存外部存储时，用它释放中止回调 |

### 为什么中止回调很重要

`clearml-agent` 停止任务的方式是请求 API 中止该任务，随后 agent 杀掉 worker 进程。它不会先发送 `SIGTERM`。如果不调用 `task.register_abort_callback(...)`，进程会在大 checkpoint 上传完成前就被杀掉。`MigrationHelper` 在进入上下文管理器时注册该回调：`_on_abort` 在 agent 的线程上运行，置位停止标志，然后一直阻塞到 `upload_checkpoint` 完成或 `abort_timeout_seconds` 超时。

因此训练循环只需做三件事：

```python
for step in range(start, total):
    train_step()
    if time_to_save:
        migration.upload_checkpoint(path)
    if migration.should_stop():
        break
```

训练过程中的周期性上传**不会**释放回调；只有停止标志置位后的上传才会。

## 配置

```yaml
pools:
  - name: gpu-mid
    queues: [gpu-mid-p0]
    tiers: [L4]
  - name: gpu-low
    queues: [gpu-low-p0]
    tiers: [T4]
scaler:
  enable_gpu_upgrade: true
  upgrade_queue: gpu-upgrade
  upgrade_tag: migratable
  upgrade_from_tiers: [T4]
  upgrade_to_tiers: [L4]
```

升配后的 worker 先监听 `upgrade_queue`，再监听所有提供目标档位的 pool 的队列，因此克隆任务总会被优先取走。`upgrade_queue` 不需要属于任何 pool；开启升配后 `init-queues` 会创建它。

`upgrade_queue` 必须是只有目标层级监听的队列。

## 示例

[`examples/quickstart_gpu`](https://github.com/rxho/clearml-colab-autoscaler/tree/main/examples/quickstart_gpu)：`submit.py` 给任务打上 `migratable` 标签并入队到 `gpu-low-p1`；`train.py` 恢复父任务的 checkpoint，并每 25 步上传一次新的 checkpoint。
