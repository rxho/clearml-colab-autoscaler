# Native Colab TPU

Colab TPU v5e and v6e runtimes are the tiers `V5E1` and `V6E1`. TPU tiers have their own queues and caps and their own worker-id resource, and they never share a queue with a GPU tier.

## Queues

```yaml
scaler:
  queues: [gpu-high-p0, gpu-low-p1, tpu-p0, tpu-p1]
  queue_tier_fallback:
    gpu-high-p0: [G4, A100, H100]
    gpu-low-p1: [T4]
    tpu-p0: [V5E1]
    tpu-p1: [V5E1]        # or [V6E1]
  tier_queues:
    V5E1: [tpu-p0, tpu-p1]
    V6E1: [tpu-p0, tpu-p1]
```

`validate()` refuses a config that mixes a GPU tier and a TPU tier in one queue, that lets a TPU tier watch a GPU queue, or that mixes families in an upgrade path.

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

torch.accelerator.is_available()                              # True on a TPU runtime
torch.accelerator.current_accelerator().type == "tpu"        # the check to gate on
torch.accelerator.synchronize()                               # instead of torch.tpu.synchronize()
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
