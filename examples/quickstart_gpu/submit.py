"""Create the training task off-line, declare its dataset, and queue it.

The ``migratable`` tag is what lets the scaler upgrade this task from a T4 to
an L4 once ``enable_gpu_upgrade`` is on. The task starts on ``gpu-low-p1``,
which maps to the T4 tier in ``config.example.yaml``.
"""

from __future__ import annotations

from pathlib import Path

from clearml import Task

from clearml_colab_autoscaler import declare_datasets

HERE = Path(__file__).resolve().parent
DATASET_URL = "https://storage.example.com/datasets/toy-corpus.tar.gz"


def main() -> None:
    task = Task.create(
        project_name="Examples",
        task_name="quickstart-gpu",
        script=str(HERE / "train.py"),
        working_directory=str(HERE),
        packages=True,
    )
    declare_datasets(task, {"toy_corpus": {"url": DATASET_URL, "size_gb": 0.2}})
    task.set_tags([*task.get_tags(), "migratable"])
    Task.enqueue(task, queue_name="gpu-low-p1")
    print(f"queued {task.id} on gpu-low-p1")
    task.close()


if __name__ == "__main__":
    main()
