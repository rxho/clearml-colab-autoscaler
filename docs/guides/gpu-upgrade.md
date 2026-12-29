# Lossless GPU upgrade

With `enable_gpu_upgrade: true`, a task tagged `migratable` that runs on a `T4` is moved to an `L4` (or a resident GPU) without losing its checkpoint history and without ever calling `tasks.reset`.

## The flow: acquire first

1. **Probe.** Every `upgrade_probe_interval_seconds` (default 900), and only after `upgrade_min_runtime_seconds` (default 120), the scaler looks for a running task with the `upgrade_tag` on a `upgrade_from_tiers` worker.
2. **Acquire.** A new runtime in `upgrade_to_tiers` is allocated *before* the source is touched. If no capacity is available, nothing changes.
3. **Stop the source.** The source task is stopped and the scaler waits up to `upgrade_stop_grace_seconds` (default 240) for its worker to release it, so the final checkpoint upload completes.
4. **Clone.** The task is cloned, not reset. The clone gets the source's original pip requirements (`requirements.org_pip`) instead of the agent's resolved dump, so the new agent installs what the user declared.
5. **Enqueue.** The clone goes to `upgrade_queue` (default `gpu-upgrade`), which only `L4` listens to.
6. **Verify.** The scaler waits up to `upgrade_verify_seconds` (default 30) for the clone to start iterating, then releases the `T4`.

The parent task keeps its plots, models, and artifacts. The clone links back to it.

## Task side: `MigrationHelper`

```python
from clearml_colab_autoscaler import MigrationHelper

with MigrationHelper(task) as migration:  # registers the abort callback
    checkpoint, generation = migration.load_parent_checkpoint()
    ...
    migration.upload_checkpoint("ckpt/latest.pt")  # sets the artifact on the task
```

| Call | What it does |
| --- | --- |
| `MigrationHelper(task, artifact_name="latest_checkpoint", r2_uri_env="CHECKPOINT_R2_URI", abort_timeout_seconds=180)` | Installs `SIGTERM` / `SIGINT` handlers and registers ClearML's abort callback |
| `load_parent_checkpoint(dest_path=None)` | Returns `(path, generation)` of the nearest ancestor's checkpoint, walking up to 16 parents; falls back to the file in `r2_uri_env` |
| `derive_seed(base_seed)` | A stable per-generation seed; generation 0 keeps the base seed |
| `upload_checkpoint(path)` | Uploads `path` as `artifact_name` with `wait_on_upload=True`. After a stop was requested it also releases the abort callback |
| `should_stop()` | True once a stop signal or an abort arrived; check it every step |
| `mark_checkpoint_done()` | Releases the abort callback when the checkpoint went to external storage instead |

### Why the abort callback matters

`clearml-agent` stops a task by asking the API to abort it; the agent then kills the worker process. It does not send `SIGTERM` first. Without `task.register_abort_callback(...)` the process dies before a large checkpoint finishes uploading. `MigrationHelper` registers that callback on entering the context manager: `_on_abort` runs on the agent's thread, sets the stop flag, and blocks until `upload_checkpoint` finishes or `abort_timeout_seconds` elapses.

The training loop therefore only needs three things:

```python
for step in range(start, total):
    train_step()
    if time_to_save:
        migration.upload_checkpoint(path)
    if migration.should_stop():
        break
```

Periodic mid-training uploads do **not** release the callback; only an upload after the stop flag does.

## Configuration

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

The upgraded worker listens to `upgrade_queue` first, then to every queue of the pools that offer the target tier, so the clone is picked up ahead of anything else. `upgrade_queue` needs no pool of its own; with the upgrade enabled, `init-queues` creates it.

## Example

[`examples/quickstart_gpu`](https://github.com/rxho/clearml-colab-autoscaler/tree/main/examples/quickstart_gpu): `submit.py` tags the task `migratable` and enqueues it on `gpu-low-p1`; `train.py` restores the parent checkpoint and uploads a new one every 25 steps.
