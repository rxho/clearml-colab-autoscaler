# Native Colab TPU

Colab TPU v5e and v6e runtimes are the tiers `V5E1` and `V6E1`. TPU tiers have their own queues and caps and their own worker-id resource, and they never share a queue with a GPU tier.

## Queues

```yaml
pools:
  - name: gpu-high
    queues: [gpu-high-p0, gpu-high-p1]
    tiers: [G4, A100, H100]
  - name: gpu-low
    queues: [gpu-low-p0, gpu-low-p1]
    tiers: [L4, T4]
  - name: tpu
    queues: [tpu-p0, tpu-p1]
    tiers: [V5E1]          # or [V6E1]
colab:
  max_account_tpu: 1
```

A TPU pool is just a pool whose tiers are TPU tiers. `validate()` refuses a pool that mixes a GPU tier and a TPU tier, an `extra_queues` entry that points at a pool of the other family, or an upgrade path across families. A worker's queue list is built from its pool, so a TPU runtime never listens to a GPU queue.

## How a TPU runtime is provisioned

1. `colab new --tpu` with `create_request_timeout_seconds` (default 300); cold TPU assignments exceed the CLI's default HTTP timeout.
2. `clearml-agent --cpu-only`, because the VM has no CUDA device, with `PJRT_DEVICE=TPU` exported.
3. Worker id `cml-colab:tpu:V5E1:<session>`: `tpu_resource_name` replaces the `gpu` label.
4. `max_account_tpu` (default 1) counts every active TPU session on the account.

TPU tiers never take `--high-mem` and have no NVIDIA NVML, so they never appear in the GPU utilization or power series.

## Field notes: Colab TPU v5e with TorchTPU

### It is `TorchTPU`, not `torch_xla`

Colab's TPU v5e image ships PyTorch's native `TorchTPU` backend (the `PrivateUse1` device). Nothing imports `torch_xla`, and nothing calls `xm.*`.

### Readiness and synchronization

```python
import torch

torch.accelerator.is_available()  # True on a TPU runtime
torch.accelerator.current_accelerator().type == "tpu"  # the check to gate on
torch.accelerator.synchronize()  # instead of torch.tpu.synchronize()
```

Do not use `torch.tpu.is_available()` or `torch.tpu.synchronize()`: the native backend registers under `torch.accelerator`, and those entry points do not exist on every build.

### One process owns the chip

Importing `torch` opens `/dev/vfio/0` through `PjRtCApiClient` and takes an **exclusive lock** on the TPU. A second process that imports `torch` cannot attach. In a ClearML setup that means:

- Run training **in-process**. Do not write a wrapper task that spawns a child Python process for the real training script.
- Keep `DataLoader(num_workers=0)`; each worker process would import `torch`.
- Do not shell out to Python helpers that import `torch`.

### Example

[`examples/tpu_v5e_torch`](https://github.com/rxho/clearml-colab-autoscaler/tree/main/examples/tpu_v5e_torch) submits an in-process training loop to `tpu-p1`.

## Troubleshooting

See [Troubleshooting](../reference/troubleshooting.md#cold-tpu-timeouts): the `create_request_timeout_seconds` timeout and the delayed `[?]` orphan sweep.

### Field note: HTTP 502 on TPU allocations

Two causes seen in production:

1. **A brand-new Colab account never opened Colab in a browser.** Until `https://colab.research.google.com/` has been opened once with that account and the Terms of Service accepted, the first allocation fails with `502`. `auth login` prints a reminder; do it once per new account.
2. **Backend TPU capacity timeout at about 240 seconds.** GPU tiers may allocate in seconds while TPU pools time out at Colab's frontend gateway: `V6E1` in general, and `V5E1` during peak US hours.

Use `V5E1` as the primary TPU tier; it is the one that allocates reliably. If 502 persists, verify the account is activated with a quick GPU probe (allocate a `T4` once), then retry the TPU.
