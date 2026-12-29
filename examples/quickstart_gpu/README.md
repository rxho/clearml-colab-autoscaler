# quickstart_gpu

A minimal task that moves from a Colab T4 to an L4 without losing a step.

| File | Purpose |
| --- | --- |
| `submit.py` | `Task.create`, `declare_datasets`, the `migratable` tag, `Task.enqueue` on `gpu-low-p1` |
| `train.py` | Training loop with `Task.init`, `ensure_datasets`, `MigrationHelper`, scalar reporting |

## Run it

```bash
export CLEARML_API_HOST=...   # or rely on ~/clearml.conf
python examples/quickstart_gpu/submit.py
```

An agent on the `gpu-low-p1` queue picks the task up. The pool layout this
example assumes:

```yaml
pools:
  - name: gpu-mid
    queues: [gpu-mid-p0, gpu-mid-p1]
    tiers: [L4]
  - name: gpu-low
    queues: [gpu-low-p0, gpu-low-p1]
    tiers: [T4]
scaler:
  enable_gpu_upgrade: true
  upgrade_queue: gpu-upgrade
  upgrade_from_tiers: [T4]
  upgrade_to_tiers: [L4]
```

With those settings the scaler:

1. acquires an L4 before touching the T4,
2. clones the task with its original `org_pip` requirements,
3. waits for the clone to run, and only then releases the T4.

`train.py` never calls `tasks.reset`, so the parent keeps its plots and models.
PyTorch is optional; without it the loop runs on plain Python.

To try the loop without ClearML, set `CLEARML_OFFLINE_MODE=1` (dry-run mode).
