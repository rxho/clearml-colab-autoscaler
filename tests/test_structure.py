from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from clearml_colab_autoscaler import (
    bootstrap,
    common,
    driver,
    orphan_watch,
    policy,
    recovery,
    scaler,
    spinup,
    state,
    upgrade,
    usage,
)

ROOT = Path(__file__).resolve().parents[1] / "src" / "clearml_colab_autoscaler"

SPLIT_MODULES = [
    "bootstrap",
    "common",
    "orphan_watch",
    "policy",
    "recovery",
    "spinup",
    "state",
    "upgrade",
    "usage",
]


@pytest.mark.parametrize("module", SPLIT_MODULES)
def test_split_modules_import_on_their_own(module: str) -> None:
    """Each extracted module loads by itself, so the import graph is acyclic."""
    code = (
        "import clearml_colab_autoscaler.scaler, clearml_colab_autoscaler.driver\n"
        "import importlib\n"
        f"loaded = importlib.import_module('clearml_colab_autoscaler.{module}').__name__\n"
        "print(loaded)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith(module)


def test_scaler_reexports_point_at_the_extracted_definitions() -> None:
    assert scaler.ScalerState is state.ScalerState
    assert scaler.ScalerAction is common.ScalerAction
    assert scaler.as_timestamp is common.as_timestamp
    assert scaler._clone_task_id is recovery._clone_task_id
    assert scaler._org_pip_requirements is recovery._org_pip_requirements
    assert scaler._artifact_keys is recovery._artifact_keys
    assert issubclass(scaler.ColabPoolScaler, recovery.OrphanRecoveryMixin)
    assert issubclass(scaler.ColabPoolScaler, upgrade.UpgradeMixin)
    assert issubclass(scaler.ColabPoolScaler, spinup.AsyncSpinUpMixin)
    assert issubclass(scaler.ColabPoolScaler, usage.UsageMixin)
    assert issubclass(scaler.ColabPoolScaler, policy.PolicyMixin)
    assert scaler.PREEMPT_REASON == policy.PREEMPT_REASON
    # Internal helpers the tests call directly still live on the scaler.
    for name in (
        "_recover_stopped_worker_tasks",
        "_sweep_ghost_workers",
        "_recover_orphan_task",
        "_reconcile_upgrades",
        "_restore_org_pip",
        "inflight_lanes",
    ):
        assert callable(getattr(scaler.ColabPoolScaler, name))


def test_driver_reexports_the_bootstrap_renderers() -> None:
    assert driver.render_clearml_conf is bootstrap.render_clearml_conf
    assert driver.render_bootstrap_script is bootstrap.render_bootstrap_script
    assert driver._daemon_launch is bootstrap._daemon_launch
    assert driver._prefetch_daemon_launch is bootstrap._prefetch_daemon_launch
    assert issubclass(driver.ColabDriver, orphan_watch.OrphanWatchMixin)


def test_the_split_modules_are_dressed_for_contributors() -> None:
    def lines(name: str) -> int:
        return len((ROOT / name).read_text().splitlines())

    # The point of the split: no module carries the whole scheduler anymore.
    assert lines("scaler.py") < 1150
    assert lines("driver.py") < 1200
    for name in SPLIT_MODULES:
        assert (ROOT / f"{name}.py").read_text().startswith('"""'), name
