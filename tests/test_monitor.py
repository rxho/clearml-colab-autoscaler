from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from clearml_colab_autoscaler.colab_cli import ColabUsage
from clearml_colab_autoscaler.config import PoolConfig, ScalerConfig
from clearml_colab_autoscaler.monitor import (
    GPU_METRIC_HASH,
    ClearMLTaskLogHandler,
    PoolMonitor,
)
from clearml_colab_autoscaler.scaler import ScalerState

NOW = 1_700_000_000.0


class NS:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


def make_monitor(
    tmp_path: Path,
    **config_overrides: object,
) -> tuple[PoolMonitor, Any, ScalerState, dict[str, Any]]:
    values: dict[str, object] = {"state_dir": str(tmp_path)}
    values.update(config_overrides)
    config = ScalerConfig(**values)  # type: ignore[arg-type]
    state = ScalerState(config.state_path)
    state.load()
    api = MagicMock()
    clock = {"now": NOW, "stats": {"util": 100, "power": 60}}
    monitor = PoolMonitor(api, config, state, clock=lambda: clock["now"])
    return monitor, api, state, clock


def worker(worker_id: str, task: object = None, queues: tuple[str, ...] = ()) -> NS:
    return NS(
        id=worker_id,
        task=task,
        queue=None,
        queues=[NS(name=name) for name in queues],
        last_report_time=NOW - 5,
    )


def scalar_map(requests: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    return {
        (entry["metric"], entry["variant"]): entry["value"]
        for entry in requests
        if entry["type"] == "training_stats_scalar"
    }


def test_monitor_reports_balance_burn_utilization_and_gpu_power(tmp_path: Path) -> None:
    assert GPU_METRIC_HASH == hashlib.md5(b":monitor:gpu").hexdigest()
    monitor, api, state, clock = make_monitor(
        tmp_path,
        pools=[
            PoolConfig("l4", ["q0"], ["L4"]),
            PoolConfig("t4", ["q1"], ["T4"], idle_timeout_minutes=0),
        ],
    )
    busy_l4 = worker("cml-colab:gpu:L4:cml-colab-l4-a1", task=NS(id="task-1"), queues=("q0",))
    idle_t4 = worker("cml-colab:gpu:T4:cml-colab-t4-b2", queues=("q1",))
    external = worker("external-gpu-1:gpu0", task=NS(id="task-2"), queues=("q0",))
    state.sessions["cml-colab-t4-b2"] = {"idle_since": clock["now"] - 60}
    gpu_bucket = {
        "v1": {"variant": "gpu_0_utilization", "value": 85},
        "v2": {"variant": "gpu_0_power_draw", "value": 54},
        "v3": {"variant": "gpu_0_mem_usage", "value": 4096},
        "v4": {"variant": "gpu_0_temperature", "value": 55},
    }
    external_bucket = {
        "v1": {"variant": "gpu_0_utilization", "value": 20},
        "v2": {"variant": "gpu_0_power_draw", "value": 200},
    }

    def tasks_get_all(**kwargs: object) -> NS:
        if "id" in kwargs:
            return NS(
                tasks=[
                    NS(id="task-1", name="t1", last_metrics={GPU_METRIC_HASH: gpu_bucket}),
                    NS(id="task-2", name="t2", last_metrics={GPU_METRIC_HASH: external_bucket}),
                ]
            )
        return NS(tasks=[NS(id="mon-1", name="Colab Pool Monitor", status="in_progress")])

    api.tasks.get_all.side_effect = tasks_get_all
    usage = ColabUsage(balance=100.0, usage_rate=6.0, active_assignments=2)
    sessions = [
        NS(name="cml-colab-l4-a1", hardware="L4"),
        NS(name="cml-colab-t4-b2", hardware="T4"),
    ]
    queues = {"q0": NS(entries=[NS(task="pending-1")]), "q1": NS(entries=[])}
    kwargs = {
        "sessions": sessions,
        "managed": [busy_l4, idle_t4],
        "external": [external],
        "queues": queues,
        "usage": usage,
    }

    telemetry = monitor.report(now=clock["now"], **kwargs)
    api.tasks.create.assert_not_called()
    api.tasks.started.assert_not_called()
    assert state.monitor_task_id == "mon-1"
    assert state.monitor_step == 1
    assert telemetry["idle_burn_cu_hr"] == 1.32
    assert telemetry["workers"]["cml-colab-l4-a1"]["power_tdp_pct"] == 75.0
    assert telemetry["workers"]["cml-colab-l4-a1"]["mem_usage"] == 4096
    assert telemetry["workers"]["external-gpu-1:gpu0"]["power_tdp_pct"] is None
    assert telemetry["pool"]["slot_busy_pct"] == 50.0
    assert telemetry["pool"]["avg_gpu_util_pct"] == 52.5
    assert telemetry["pool"]["avg_power_tdp_pct"] == 75.0
    assert telemetry["pool"]["queue_backlog"] == 1
    assert telemetry["alerts"] == []

    requests = api.events.add_batch.call_args.kwargs["requests"]
    scalars = scalar_map(requests)
    assert scalars[("Colab / Balance (CU)", "balance")] == 100.0
    assert scalars[("Colab / Usage Rate (CU/hr)", "total")] == 6.0
    assert scalars[("Colab / Usage Rate (CU/hr)", "idle_burn")] == 1.32
    assert scalars[("Colab / Hours Remaining", "hours")] == pytest.approx(100.0 / 6.0)
    assert scalars[("Pool / Utilization (%)", "avg_gpu_util_pct")] == 52.5
    assert scalars[("Pool / Utilization (%)", "avg_power_tdp_pct")] == 75.0
    assert scalars[("Pool / Active Workers", "queue_backlog")] == 1
    assert scalars[("Pool / Max Warm Idle (min)", "minutes")] == 1.0
    assert scalars[("Worker / GPU Utilization (%)", "external-gpu-1:gpu0")] == 20.0
    assert scalars[("Worker / GPU Power (W)", "cml-colab-l4-a1")] == 54.0
    assert scalars[("Worker / GPU Power (% TDP)", "cml-colab-l4-a1")] == 75.0
    assert {entry["iter"] for entry in requests} == {0}

    clock["now"] += 300
    monitor.report(now=clock["now"], **kwargs)
    api.tasks.create.assert_not_called()
    assert state.monitor_task_id == "mon-1"
    assert state.monitor_step == 2


def test_monitor_distinguishes_scheduling_fault_vs_demand_drought(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monitor, api, state, clock = make_monitor(
        tmp_path,
        pools=[PoolConfig("main", ["q0", "q1"], ["L4", "T4"], idle_timeout_minutes=0)],
        warm_idle_alert_minutes=15,
    )
    now = clock["now"]
    state.sessions["cml-colab-t4-a1"] = {"idle_since": now - 16 * 60}
    state.sessions["cml-colab-l4-b2"] = {"idle_since": now - 16 * 60}
    worker_a = worker("cml-colab:gpu:T4:cml-colab-t4-a1", queues=("q0",))
    worker_b = worker("cml-colab:gpu:L4:cml-colab-l4-b2", queues=("q1",))
    api.tasks.get_all.side_effect = lambda **kwargs: NS(
        tasks=[NS(id="mon-1", name="Colab Pool Monitor", status="in_progress")]
    )
    queues = {"q0": NS(entries=[NS(task="pending-1")]), "q1": NS(entries=[])}
    caplog.set_level(logging.WARNING, logger="clearml_colab_autoscaler")

    telemetry = monitor.report(
        sessions=[],
        managed=[worker_a, worker_b],
        external=[],
        queues=queues,
        now=now,
        usage=None,
    )
    by_kind = {alert["kind"]: alert["session"] for alert in telemetry["alerts"]}
    assert by_kind["WARM_GPU_IDLE_SCHEDULING_FAULT"] == "cml-colab-t4-a1"
    assert by_kind["WARM_GPU_IDLE_DEMAND_DROUGHT"] == "cml-colab-l4-b2"
    assert telemetry["idle_burn_cu_hr"] == pytest.approx(1.32 + 2.73)
    assert "WARM_GPU_IDLE_SCHEDULING_FAULT" in caplog.text
    assert "WARM_GPU_IDLE_DEMAND_DROUGHT" in caplog.text
    requests = api.events.add_batch.call_args.kwargs["requests"]
    log_events = [entry for entry in requests if entry["type"] == "log"]
    assert log_events and all("WARM_GPU_IDLE" in entry["msg"] for entry in log_events)
    # Diagnostics only alert: the warm sessions and their state are untouched.
    assert state.sessions["cml-colab-t4-a1"]["idle_since"] == now - 16 * 60
    assert state.sessions["cml-colab-l4-b2"]["idle_since"] == now - 16 * 60


def test_monitor_detects_sustained_gpu_underutilization_and_resets_when_healthy(
    tmp_path: Path,
) -> None:
    monitor, api, state, clock = make_monitor(tmp_path)
    busy = worker("cml-colab:gpu:L4:cml-colab-l4-a1", task=NS(id="task-1"), queues=("q0",))
    state.monitor_task_id = "mon-1"

    def tasks_get_all(**kwargs: object) -> NS:
        stats = clock["stats"]
        bucket = {
            "v1": {"variant": "gpu_0_utilization", "value": stats["util"]},
            "v2": {"variant": "gpu_0_power_draw", "value": stats["power"]},
        }
        return NS(tasks=[NS(id="task-1", name="t1", last_metrics={GPU_METRIC_HASH: bucket})])

    api.tasks.get_all.side_effect = tasks_get_all
    clock["stats"] = {"util": 10, "power": 20}  # L4: 20 W / 72 W TDP = 27.8%
    t0 = clock["now"]

    telemetry = monitor.report(
        sessions=[],
        managed=[busy],
        external=[],
        queues={},
        now=t0,
        usage=None,
    )
    assert telemetry["alerts"] == []
    assert list(state.underutil_since) == ["cml-colab-l4-a1|task-1"]

    clock["now"] = t0 + 16 * 60
    telemetry = monitor.report(
        sessions=[],
        managed=[busy],
        external=[],
        queues={},
        now=clock["now"],
        usage=None,
    )
    assert [alert["kind"] for alert in telemetry["alerts"]] == ["GPU_UNDERUTILIZED"]
    assert telemetry["alerts"][0]["session"] == "cml-colab-l4-a1"

    clock["now"] = t0 + 32 * 60
    clock["stats"] = {"util": 95, "power": 60}  # 83% of TDP: healthy
    telemetry = monitor.report(
        sessions=[],
        managed=[busy],
        external=[],
        queues={},
        now=clock["now"],
        usage=None,
    )
    assert [alert["kind"] for alert in telemetry["alerts"]] == []
    assert state.underutil_since == {}


class _FakeEntityList:
    """Mimics ClearML APIClient EntityList (iterable, not a list subclass)."""

    def __init__(self, items: list[object]) -> None:
        self._items = items

    def __iter__(self):
        return iter(self._items)


def test_monitor_accepts_list_responses_from_real_clearml_apiclient(tmp_path: Path) -> None:
    """ClearML APIClient.*.get_all returns a custom EntityList, not a wrapper object."""
    api = MagicMock()
    api.projects.get_all.return_value = _FakeEntityList([NS(id="proj-1", name="DevOps")])
    api.tasks.get_all.side_effect = [
        _FakeEntityList(
            [
                NS(
                    id="task-gpu",
                    name="train",
                    last_metrics={
                        GPU_METRIC_HASH: {
                            "a": {"variant": "gpu_0_utilization", "value": 88.0},
                            "b": {"variant": "gpu_0_power_draw", "value": 64.8},
                        }
                    },
                )
            ]
        ),
        _FakeEntityList(
            [
                NS(id="other-task", name="Colab Pool Monitor Archive", status="in_progress"),
                NS(id="mon-1", name="Colab Pool Monitor", status="created"),
            ]
        ),
    ]
    config = ScalerConfig(state_dir=str(tmp_path), monitor_project="DevOps")
    state = ScalerState(config.state_path)
    monitor = PoolMonitor(api, config, state)
    telemetry = monitor.report(
        sessions=[NS(name="cml-colab-l4-abc123", hardware="L4")],
        managed=[NS(id="cml-colab:gpu:L4:cml-colab-l4-abc123", task=NS(id="task-gpu"))],
        external=[],
        queues={},
        now=1_700_000_000.0,
        usage=ColabUsage(balance=2000.0, usage_rate=2.73, active_assignments=1),
    )
    assert state.monitor_task_id == "mon-1"
    api.tasks.started.assert_called_once_with(task="mon-1", force=True)
    row = telemetry["workers"]["cml-colab-l4-abc123"]
    assert row["gpu_utilization"] == 88.0
    assert row["power_draw"] == 64.8
    assert row["power_tdp_pct"] == 90.0
    assert api.events.add_batch.called


def test_tpu_workers_skip_gpu_underutil_and_tdp(tmp_path: Path) -> None:
    monitor, api, state, clock = make_monitor(tmp_path)
    gpu = worker("cml-colab:gpu:L4:cml-colab-l4-a1", task=NS(id="task-1"), queues=("q0",))
    tpu = worker("cml-colab:tpu:V5E1:cml-colab-v5e1-b2", task=NS(id="task-2"), queues=("tpu-p0",))
    idle_tpu = worker("cml-colab:tpu:V5E1:cml-colab-v5e1-idle", queues=("tpu-p0",))
    state.monitor_task_id = "mon-1"
    gpu_bucket = {
        "v1": {"variant": "gpu_0_utilization", "value": 95},
        "v2": {"variant": "gpu_0_power_draw", "value": 60},
    }
    tpu_bucket = {"v1": {"variant": "gpu_0_utilization", "value": 3}}

    def tasks_get_all(**kwargs: object) -> NS:
        return NS(
            tasks=[
                NS(id="task-1", name="g", last_metrics={GPU_METRIC_HASH: gpu_bucket}),
                NS(id="task-2", name="t", last_metrics={GPU_METRIC_HASH: tpu_bucket}),
            ]
        )

    api.tasks.get_all.side_effect = tasks_get_all
    telemetry = monitor.report(
        sessions=[],
        managed=[gpu, tpu, idle_tpu],
        external=[],
        queues={},
        now=clock["now"],
        usage=None,
    )
    tpu_row = telemetry["workers"]["cml-colab-v5e1-b2"]
    assert tpu_row["tier"] == "V5E1"
    assert tpu_row["power_tdp_pct"] is None
    assert telemetry["pool"]["avg_gpu_util_pct"] == 95.0  # TPU row does not distort
    assert telemetry["idle_burn_cu_hr"] == 3.43  # tier_cu_per_hour["V5E1"]
    assert telemetry["alerts"] == []  # 3% util on a TPU must never alert


def test_log_handler_forwards_redacted_lifecycle_and_bounds_buffer(tmp_path: Path) -> None:
    monitor, api, state, _clock = make_monitor(tmp_path)
    state.monitor_task_id = "mon-1"
    monitor.attach_log_handler()
    package_logger = logging.getLogger("clearml_colab_autoscaler.tests")
    try:
        package_logger.info("SPIN_UP created session")
        package_logger.info("ordinary debug-like information")
        package_logger.warning("tick summary should be dropped")
        package_logger.warning("SKIP_COOLDOWN should be dropped")
        package_logger.warning("secret_key=forwarded-secret-value")
        package_logger.error("worker failed")
        logging.getLogger("clearml_colab_autoscaler.monitor").warning("self log")
        assert monitor.flush_logs() == 3
        requests = api.events.add_batch.call_args.kwargs["requests"]
        assert [entry["level"] for entry in requests] == ["info", "warning", "error"]
        assert all(entry["task"] == "mon-1" and entry["type"] == "log" for entry in requests)
        assert "forwarded-secret-value" not in str(requests)
        assert "REDACTED" in requests[1]["msg"]
        assert monitor.flush_logs() == 0
        assert api.events.add_batch.call_count == 1
    finally:
        monitor.detach_log_handler()
    assert monitor._log_handler is None

    handler = ClearMLTaskLogHandler()
    for index in range(205):
        record = logging.LogRecord(
            "clearml_colab_autoscaler.tests", logging.ERROR, __file__, 1, f"e{index}", (), None
        )
        handler.emit(record)
    drained = handler.drain()
    assert len(drained) == 200
    assert drained[0][2].endswith("e5")
    assert handler.drain() == []


def test_attach_log_handler_preserves_debug_level(tmp_path: Path) -> None:
    package_logger = logging.getLogger("clearml_colab_autoscaler")
    prev = package_logger.level
    package_logger.setLevel(logging.DEBUG)
    try:
        monitor, _api, _state, _clock = make_monitor(tmp_path, monitor_forward_logs=True)
        monitor.attach_log_handler()
        assert package_logger.level == logging.DEBUG
        monitor.detach_log_handler()
        assert package_logger.level == logging.DEBUG
    finally:
        package_logger.setLevel(prev)


def test_per_account_scalars_only_in_multi_account_mode(tmp_path: Path) -> None:
    monitor, api, state, clock = make_monitor(tmp_path)
    state.monitor_task_id = "mon-1"
    single = {"a": ColabUsage(10.0, 1.0, 1)}
    both = {
        "a": ColabUsage(1.0, 2.0, 1),
        "b": ColabUsage(40.0, 3.0, 2),
    }
    busy = worker("cml-colab:gpu:L4:cml-colab-l4-a1", task=NS(id="task-1"), queues=("q0",))
    for usages, expected in ((single, 0), (both, 6)):
        api.events.add_batch.reset_mock()
        telemetry = monitor.report(
            sessions=[
                NS(
                    name="cml-colab-l4-a1",
                    hardware="L4",
                    endpoint_id="ep",
                    shape="standard",
                    variant="GPU",
                    account="b",
                )
            ],
            managed=[busy],
            external=[],
            queues={},
            now=clock["now"],
            usage=ColabUsage(41.0, 5.0, 3),
            account_usages=usages,
        )
        requests = api.events.add_batch.call_args.kwargs["requests"]
        scalars = scalar_map(requests)
        assert sum(1 for (_, variant) in scalars if variant.startswith("acct:")) == expected
        # Aggregate series are unchanged.
        assert scalars[("Colab / Balance (CU)", "balance")] == 41.0
        assert scalars[("Colab / Usage Rate (CU/hr)", "total")] == 5.0
        assert telemetry["workers"]["cml-colab-l4-a1"]["account"] == "b"
    assert scalars[("Colab / Balance (CU)", "acct:a")] == 1.0
    assert scalars[("Colab / Balance (CU)", "acct:b")] == 40.0
    assert scalars[("Colab / Usage Rate (CU/hr)", "acct:b")] == 3.0
    assert scalars[("Pool / Active Assignments", "acct:a")] == 1
