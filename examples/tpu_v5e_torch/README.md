# tpu_v5e_torch

Native `TorchTPU` training on a Colab TPU v5e, queued on `tpu-p1`.

| File | Purpose |
| --- | --- |
| `submit_tpu.py` | `Task.create` + `Task.enqueue(..., queue_name="tpu-p1")` |
| `train_tpu.py` | In-process training with `torch.accelerator` checks and `synchronize()` |

## The three rules of a Colab TPU v5e

1. **It is `TorchTPU`, not `torch_xla`.** Colab's v5e image ships PyTorch's native
   `PrivateUse1` backend. Readiness is
   `torch.accelerator.is_available()` and
   `torch.accelerator.current_accelerator().type == "tpu"`.
   Do not call `torch.tpu.is_available()` or `torch.tpu.synchronize()`; use
   `torch.accelerator.synchronize()`.
2. **The chip is locked by the first process.** Importing `torch` opens
   `/dev/vfio/0` through `PjRtCApiClient` and holds an exclusive lock. A child
   Python process that imports `torch` fails to attach, so never spawn
   subprocesses that touch the TPU from a ClearML wrapper task. Train in-process,
   and keep `DataLoader(num_workers=0)`.
3. **Each account holds one GPU slot and one TPU slot.** They can run at the same
   time, but a pool is either GPU or TPU, so GPU and TPU queues never mix.
   `max_account_tpu` (default 1) caps the account's TPU sessions.

## Run it

```bash
python examples/tpu_v5e_torch/submit_tpu.py
```

The TPU pool this queue belongs to:

```yaml
pools:
  - name: tpu
    queues: [tpu-p0, tpu-p1]
    tiers: [V5E1]        # or [V6E1]
colab:
  max_account_tpu: 1
```

The scaler provisions a `V5E1` runtime (`colab new --tpu`), starts a `--cpu-only`
agent with `PJRT_DEVICE=TPU`, and the task runs on the worker id
`cml-colab:tpu:V5E1:<session>`.
