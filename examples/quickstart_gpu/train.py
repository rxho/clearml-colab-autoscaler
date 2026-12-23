"""Training loop that survives a GPU-tier upgrade.

Run by a ClearML agent on any worker: a resident GPU, a Colab T4, or the L4
the scaler upgrades the task to. PyTorch is optional; without it the loop runs
on plain Python so the script is testable anywhere.

What makes the upgrade lossless:

* ``MigrationHelper`` registers ClearML's abort callback, so the agent holds its
  kill signal while the final checkpoint uploads.
* The loop checks ``should_stop()`` every step and uploads one checkpoint before
  exiting.
* On the clone, ``load_parent_checkpoint()`` restores the newest checkpoint
  attached to the parent task.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

from clearml import Logger, Task

from clearml_colab_autoscaler import MigrationHelper, ensure_datasets

try:
    import torch
except ImportError:  # pure-Python fallback
    torch = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("quickstart_gpu")

CHECKPOINT = Path("checkpoints/latest.pkl")
STEPS_PER_EPOCH = 200
CHECKPOINT_EVERY = 25


def make_model() -> object:
    if torch is not None:
        return torch.nn.Linear(32, 1)
    return {"weight": [0.0] * 32, "bias": 0.0, "step": 0}


def step(model: object, index: int) -> float:
    """One optimisation step; returns the loss."""
    if torch is not None:
        assert isinstance(model, torch.nn.Linear)
        features = torch.randn(8, 32)
        loss = model(features).pow(2).mean()
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter -= 0.05 * parameter.grad
        return float(loss)
    assert isinstance(model, dict)
    target = (index % 7) / 7.0
    prediction = sum(model["weight"]) / 32.0 + model["bias"]
    error = prediction - target
    model["weight"] = [w - 0.01 * error / 32.0 for w in model["weight"]]
    model["bias"] -= 0.01 * error
    return error * error


def main() -> None:
    task = Task.init(project_name="Examples", task_name="quickstart-gpu", auto_log_framework=False)
    mounts = ensure_datasets(task)
    logger.info("datasets mounted at %s", mounts)

    model = make_model()
    start_step = 0
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

    with MigrationHelper(task) as migration:
        checkpoint, generation = migration.load_parent_checkpoint()
        if checkpoint is not None:
            model = pickle.loads(checkpoint.read_bytes())
            start_step = int(model["step"]) if isinstance(model, dict) else start_step
            logger.info("resumed from generation %d", generation)

        reporter = Logger.current_logger()
        for index in range(start_step, STEPS_PER_EPOCH):
            loss = step(model, index)
            reporter.report_scalar("train", "loss", loss, iteration=index)
            if (index + 1) % CHECKPOINT_EVERY == 0 or index + 1 == STEPS_PER_EPOCH:
                if isinstance(model, dict):
                    model["step"] = index + 1
                if torch is not None:
                    torch.save(model.state_dict(), CHECKPOINT)
                else:
                    CHECKPOINT.write_bytes(pickle.dumps(model))
                migration.upload_checkpoint(CHECKPOINT)
            if migration.should_stop():
                logger.info("stop requested at step %d; checkpoint uploaded", index)
                break
    task.close()


if __name__ == "__main__":
    main()
