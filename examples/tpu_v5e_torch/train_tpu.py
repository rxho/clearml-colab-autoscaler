"""Native in-process TorchTPU training for a Colab TPU v5e runtime.

Colab TPU v5e ships PyTorch's native ``TorchTPU`` backend (``PrivateUse1``),
not ``torch_xla``. The accelerator is reached through ``torch.accelerator``:

* ``torch.accelerator.is_available()`` instead of ``torch.tpu.is_available()``
* ``torch.accelerator.current_accelerator().type == "tpu"``
* ``torch.accelerator.synchronize()`` instead of ``torch.tpu.synchronize()``

Importing ``torch`` takes an exclusive lock on the TPU chip (``/dev/vfio/0``,
``PjRtCApiClient``). A child process that imports ``torch`` cannot get it, so
training stays in this process: no ``multiprocessing``, no ``subprocess`` that
touches the TPU, no ``num_workers > 0`` data loaders.
"""

from __future__ import annotations

import logging

from clearml import Logger, Task

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("tpu_v5e_torch")

STEPS = 500


def tpu_type() -> str:
    """Return the accelerator type, or an empty string when none is visible."""
    import torch

    if not torch.accelerator.is_available():
        return ""
    accelerator = torch.accelerator.current_accelerator()
    return accelerator.type if accelerator is not None else ""


def main() -> None:
    task = Task.init(project_name="Examples", task_name="tpu-v5e-torch", auto_log_framework=False)

    import torch

    kind = tpu_type()
    if kind != "tpu":
        raise RuntimeError(f"this script needs a TPU runtime; found {kind!r}")
    device = torch.accelerator.current_accelerator()
    logger.info("running on %s", kind)

    model = torch.nn.Linear(128, 10).to(device)
    reporter = Logger.current_logger()
    for step in range(STEPS):
        inputs = torch.randn(64, 128, device=device)
        loss = model(inputs).pow(2).mean()
        loss.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter -= 0.05 * parameter.grad
        if step % 25 == 0:
            torch.accelerator.synchronize()
            reporter.report_scalar("train", "loss", float(loss), iteration=step)
            if step % 100 == 0:
                logger.info("step %d loss %.4f", step, float(loss))
    torch.accelerator.synchronize()
    logger.info("done after %d steps", STEPS)
    task.close()


if __name__ == "__main__":
    main()
