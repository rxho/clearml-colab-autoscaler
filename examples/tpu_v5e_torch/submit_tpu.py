"""Queue the TPU training task on the ``tpu-p1`` queue.

``tpu-p1`` is a TPU-only queue: the scaler validates that GPU and TPU tiers
never share a queue, so this task can only land on a ``V5E1`` or ``V6E1``
runtime launched with ``clearml-agent --cpu-only`` and ``PJRT_DEVICE=TPU``.
"""

from __future__ import annotations

from pathlib import Path

from clearml import Task

HERE = Path(__file__).resolve().parent


def main() -> None:
    task = Task.create(
        project_name="Examples",
        task_name="tpu-v5e-torch",
        script=str(HERE / "train_tpu.py"),
        working_directory=str(HERE),
        packages=True,
    )
    Task.enqueue(task, queue_name="tpu-p1")
    print(f"queued {task.id} on tpu-p1")
    task.close()


if __name__ == "__main__":
    main()
