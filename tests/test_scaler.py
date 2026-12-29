from __future__ import annotations

import json
import logging
import threading
from dataclasses import replace as dataclasses_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from clearml_colab_autoscaler.cli import install_signal_handlers, main, restore_signal_handlers
from clearml_colab_autoscaler.colab_cli import (
    ColabAllocationError,
    ColabSession,
    ColabTransientError,
    ColabUsage,
)
from clearml_colab_autoscaler.config import (
    ColabAccountConfig,
    PoolConfig,
    ScalerConfig,
    load_config,
)
from clearml_colab_autoscaler.driver import ColabDriver
from clearml_colab_autoscaler.observability import MetricsStore, snapshot_from_pool
from clearml_colab_autoscaler.scaler import PREEMPT_REASON, ColabPoolScaler
from clearml_colab_autoscaler.webhooks import WebhookAlerter

ROOT = Path(__file__).resolve().parents[1]
SESSION = "cml-colab-l4-abc123"
WORKER_ID = f"cml-colab:gpu:L4:{SESSION}"


class NS:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


class Clock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.t = now

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _aware(clock: Clock, age: float) -> datetime:
    return datetime.fromtimestamp(clock.t - age, tz=timezone.utc)


def _session(name: str = SESSION, hardware: str = "L4") -> ColabSession:
    return ColabSession(name, "ep", hardware, "standard", "GPU")


def _worker(
    clock: Clock,
    *,
    worker_id: str = WORKER_ID,
    task: object = None,
    queue: object = None,
    queues: list[object] | None = None,
    report_age: float = 5,
) -> NS:
    return NS(
        id=worker_id,
        task=task,
        queue=queue,
        queues=queues or [],
        last_report_time=_aware(clock, report_age),
    )


def _queue(name: str, entries: list[object] | None = None, queue_id: str = "") -> NS:
    return NS(id=queue_id or name, name=name, entries=entries or [])


def _entry(clock: Clock, task_id: str, waited: float) -> NS:
    return NS(task=task_id, added=_aware(clock, waited))


LEGACY_FALLBACK = ["L4", "G4", "T4"]


def legacy_pools(queues: list[str], qtf: dict[str, list[str]] | None = None) -> list[PoolConfig]:
    """One pool per tier list, named after its tiers so lanes keep short names.

    Many tests describe a layout as queues plus the tiers each queue may
    request. This builds the equivalent pools; pools that share a tier list
    become one pool, in order of first appearance.
    """
    groups: dict[tuple[str, ...], list[str]] = {}
    for queue in queues:
        tiers = tuple(str(tier).upper() for tier in (qtf or {}).get(queue, LEGACY_FALLBACK))
        groups.setdefault(tiers, []).append(queue)
    return [
        PoolConfig(name=",".join(tiers), queues=group, tiers=list(tiers))
        for tiers, group in groups.items()
    ]


def make_scaler(
    tmp_path: Path,
    clock: Clock,
    *,
    sessions: list[ColabSession] | None = None,
    workers: list[NS] | None = None,
    queues: list[NS] | None = None,
    **config_overrides: object,
) -> tuple[ColabPoolScaler, MagicMock, MagicMock]:
    cli = MagicMock()
    cli.list_sessions.return_value = list(sessions or [])
    cli.create_session.return_value = NS(returncode=0)
    cli.exec_file.return_value = NS(returncode=0)
    keepalive = MagicMock()
    keepalive.is_running.return_value = True
    driver = ColabDriver(
        git_user="",
        git_pass="",
        extra_clearml_conf="",
        api_server="http://apiserver:8008",
        web_server="http://webserver:8080",
        files_server="http://fileserver:8081",
        access_key="access-key",
        secret_key="super-secret-value",
        auth_token="",
        extra_vm_bash_script="",
        docker_image="",
        worker_api_server="https://clearml-api.example",
        worker_web_server="https://clearml.example",
        worker_files_server="https://clearml-files.example",
        cli=cli,
        keepalive_manager=keepalive,
    )
    api = MagicMock()
    api.workers.get_all.return_value = list(workers or [])
    api.queues.get_all.return_value = list(queues or [])
    api.tasks.get_by_id.return_value = NS(tags=["preemptible"])
    values: dict[str, object] = {"state_dir": str(tmp_path)}
    values.setdefault("async_spin_up", False)
    values.setdefault("monitor_forward_logs", False)
    # The preemption tests rely on the old fixed lanes; pools make these opt-in.
    values.setdefault("high_priority_queues", ["colab-p0"])
    values.setdefault("preemptible_queues", ["colab-p2"])
    values.update(config_overrides)
    if "pools" not in values:
        values["pools"] = legacy_pools(
            values.pop("queues", ["colab-p0", "colab-p1", "colab-p2"]),
            values.pop("queue_tier_fallback", None),
        )
    if "high_priority_queues" not in values and any(
        queue not in pool.queues for pool in values["pools"] for queue in ("colab-p0",)
    ):
        values["high_priority_queues"] = []
        values["preemptible_queues"] = []
    # The old high-tier floor is now three per-tier floors.
    if "high_tier_min_cu_balance" in values:
        high = float(values.pop("high_tier_min_cu_balance"))
        values["tier_min_cu_balance"] = {tier: high for tier in ("G4", "A100", "H100")}
    values.pop("tier_queues", None)
    idle = values.pop("tier_idle_timeout_minutes", None)
    if idle:
        for pool in values["pools"]:
            timeouts = [idle[tier] for tier in pool.tiers if tier in idle]
            if timeouts:
                pool.idle_timeout_minutes = float(timeouts[0])
    config = ScalerConfig(**values)  # type: ignore[arg-type]
    scaler = ColabPoolScaler(config, driver, api, keepalive, clock=clock)
    return scaler, cli, api


def _kinds(scaler: ColabPoolScaler) -> list[str]:
    return [action.kind for action in scaler.last_actions]


def test_example_config_loads_without_secrets() -> None:
    config = load_config(ROOT / "config.example.yaml", environ={})
    assert config.session_prefix == "cml-colab-"
    assert [pool.name for pool in config.pools] == ["gpu-high", "gpu-mid", "gpu-low", "tpu"]
    assert config.all_queues()[0] == "gpu-high-p0"
    assert config.pool_for_queue("gpu-low-p0").tiers == ["T4"]  # type: ignore[union-attr]
    assert config.pool_by_name("gpu-mid").extra_queues == ["gpu-low-p0", "gpu-low-p1"]  # type: ignore[union-attr]
    assert config.worker_queues_for_pool(config.pool_by_name("gpu-mid"), "L4") == [  # type: ignore[arg-type]
        "gpu-mid-p0",
        "gpu-mid-p1",
        "gpu-low-p0",
        "gpu-low-p1",
    ]
    assert config.pool_for_queue("tpu-p0").tiers == ["V5E1"]  # type: ignore[union-attr]
    # Only the L4 pool is kept warm; the others drain after their own timeout.
    assert config.is_keep_warm("gpu-mid")
    assert config.effective_idle_timeout_minutes("gpu-high") == 15
    assert config.effective_idle_timeout_minutes("tpu") == 5
    assert config.effective_idle_timeout_minutes("default") == 15
    assert config.high_priority_queues == [
        "gpu-high-p0",
        "gpu-mid-p0",
        "tpu-p0",
        "gpu-low-p0",
    ]
    assert config.preemptible_queues == ["gpu-low-p1"]
    assert config.tpu_resource_name == "tpu"
    assert config.max_account_tpu == 1
    assert config.orphan_recovery_mode == "clone_if_progress"
    assert config.async_spin_up is True
    # The multi-account block is commented out: single-account by default.
    assert config.accounts == []
    assert config.account_selection_policy == "highest_balance"
    assert config.monitor_forward_logs is True
    assert config.create_request_timeout_seconds == 300
    assert config.orphan_cleanup_delay_seconds == 60
    # Observability and alerting are opt-in.
    assert config.metrics_port == 0 and config.webhook_url == ""
    assert config.metrics_bind == "127.0.0.1" and config.health_stale_seconds == 120
    assert config.tier_cu_per_hour["V5E1"] == 3.43
    assert config.tier_cu_per_hour["V6E1"] == 6.0
    assert "V5E1" not in config.tier_tdp_watts
    assert config.max_worker_age_hours == 15
    assert config.enable_gpu_upgrade is False
    assert config.secret_key == ""
    assert config.max_account_gpu is None
    assert config.tier_limits == {}
    assert config.max_alloc_backoff_seconds == 120
    assert config.upgrade_stop_grace_seconds == 240
    assert config.enable_monitor is True
    assert config.min_cu_balance == 0
    assert config.tier_min_cu_balance == {}
    assert config.tier_tdp_watts["L4"] == 72
    assert config.tier_cu_per_hour["H100"] == 18


def test_env_overrides_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("scaler:\n  max_workers: 2\n", encoding="utf-8")
    config = load_config(
        path,
        environ={
            "COLAB_SCALER_MAX_WORKERS": "4",
            "CLEARML_API_SECRET_KEY": "env-secret-value",
            "COLAB_SCALER_POOLS": '[{"name": "gpu", "queues": ["colab-p0", "colab-p1"], '
            '"tiers": ["L4"]}]',
        },
    )
    assert config.max_workers == 4
    assert config.secret_key == "env-secret-value"
    assert config.all_queues() == ["colab-p0", "colab-p1"]
    assert config.pool_for_queue("colab-p1").tiers == ["L4"]  # type: ignore[union-attr]


def test_free_worker_grace_suppresses_spin_up(tmp_path: Path) -> None:
    clock = Clock()
    external = _worker(
        clock,
        worker_id="external-gpu-1:gpu0",
        queues=[NS(name="colab-p0", id="q0")],
    )
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 30)], "q0")]
    scaler, cli, _api = make_scaler(tmp_path, clock, workers=[external], queues=queues)
    scaler.tick()
    cli.create_session.assert_not_called()
    assert "WAIT_FREE_WORKER" in _kinds(scaler)


def test_free_worker_grace_elapsed_spins_up(tmp_path: Path) -> None:
    clock = Clock()
    external = _worker(
        clock,
        worker_id="external-gpu-1:gpu0",
        queues=[NS(name="colab-p0")],
    )
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 60)])]
    scaler, cli, _api = make_scaler(tmp_path, clock, workers=[external], queues=queues)
    scaler.tick()
    cli.create_session.assert_called_once()
    assert "SPIN_UP" in _kinds(scaler)


def test_busy_external_worker_spins_up_after_min_wait(tmp_path: Path) -> None:
    clock = Clock()
    external = _worker(
        clock,
        worker_id="external-gpu-1:gpu0",
        task=NS(id="other-task"),
        queues=[NS(name="colab-p0")],
    )
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 20)])]
    scaler, cli, _api = make_scaler(tmp_path, clock, workers=[external], queues=queues)
    scaler.tick()
    cli.create_session.assert_called_once()


def test_min_queue_wait_prevents_thrash(tmp_path: Path) -> None:
    clock = Clock()
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 5)])]
    scaler, cli, _api = make_scaler(tmp_path, clock, queues=queues)
    scaler.tick()
    cli.create_session.assert_not_called()
    assert "WAIT_MIN_QUEUE" in _kinds(scaler)


def test_idle_and_booting_workers_are_not_double_provisioned(tmp_path: Path) -> None:
    clock = Clock()
    idle = _worker(clock)
    queues = [_queue("colab-p2", [_entry(clock, "task-1", 30)])]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[idle],
        queues=queues,
    )
    scaler.tick()
    cli.create_session.assert_not_called()

    clock2 = Clock()
    booting = "cml-colab-g4-boot01"
    queues = [_queue("colab-p0", [_entry(clock2, "task-2", 30)])]
    scaler, cli, _api = make_scaler(
        tmp_path / "boot",
        clock2,
        sessions=[_session(booting, "G4")],
        queues=queues,
    )
    scaler.state.sessions[booting] = {
        "created_at": clock2.t - 10,
        "first_seen_at": clock2.t - 10,
        "idle_since": None,
        "draining": False,
        "tier": "G4",
        "worker_id": "",
    }
    scaler.state.booting[booting] = {"started_at": clock2.t - 10}
    scaler.tick()
    cli.create_session.assert_not_called()


def test_external_and_unmanaged_sessions_do_not_consume_slots(tmp_path: Path) -> None:
    clock = Clock()
    external = _worker(
        clock,
        worker_id="external-gpu-1:gpu0",
        task=NS(id="busy"),
        queues=[NS(name="colab-p0")],
    )
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 30)])]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session("manual-l4")],
        workers=[external],
        queues=queues,
        max_workers=1,
    )
    scaler.tick()
    cli.create_session.assert_called_once()


def test_priority_queues_are_passed_in_order(tmp_path: Path) -> None:
    clock = Clock()
    scripts: list[str] = []

    def exec_file(session: str, path: str, **kwargs: object) -> NS:
        scripts.append(Path(path).read_text(encoding="utf-8"))
        return NS(returncode=0)

    queues = [
        _queue("colab-p2"),
        _queue("colab-p0", [_entry(clock, "task-1", 30)]),
        _queue("colab-p1"),
    ]
    scaler, cli, _api = make_scaler(tmp_path, clock, queues=queues)
    cli.exec_file.side_effect = exec_file
    scaler.tick()
    assert scripts
    assert "--queue colab-p0 colab-p1 colab-p2" in scripts[0]
    command = "clearml-agent --config-file /root/clearml.conf daemon"
    assert command in scripts[0]
    assert scripts[0].index("--config-file /root/clearml.conf") < scripts[0].index(" daemon ")


def test_idle_scale_down_after_timeout(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(clock)
    stopped = {"flag": False}

    def list_sessions() -> list[ColabSession]:
        return [] if stopped["flag"] else [_session()]

    def stop_session(name: str, *args: object, **kwargs: object) -> NS:
        stopped["flag"] = True
        assert name == SESSION
        return NS(returncode=0)

    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker],
        queues=[_queue("colab-p0"), _queue("colab-p1"), _queue("colab-p2")],
    )
    cli.list_sessions.side_effect = list_sessions
    cli.stop_session.side_effect = stop_session
    scaler.tick()
    cli.stop_session.assert_not_called()
    clock.advance(15 * 60 + 1)
    worker.last_report_time = _aware(clock, 5)
    scaler.tick()
    cli.stop_session.assert_called()
    assert stopped["flag"] is True


def test_drain_does_not_kill_running_task_and_stops_when_idle(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(clock, task=NS(id="running-task"), queue=NS(name="colab-p2", id="q2"))
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker],
        queues=[_queue("colab-p0"), _queue("colab-p1"), _queue("colab-p2")],
    )
    scaler.state.sessions[SESSION] = {
        "created_at": clock.t - (16 * 3600 + 10),
        "first_seen_at": clock.t - (16 * 3600 + 10),
        "idle_since": None,
        "draining": False,
        "tier": "L4",
        "worker_id": WORKER_ID,
    }
    scaler.tick()
    cli.stop_session.assert_not_called()
    api.tasks.stop.assert_not_called()
    assert scaler.state.sessions[SESSION]["draining"] is True

    worker.task = None
    scaler.tick()
    cli.stop_session.assert_called()
    assert cli.stop_session.call_args.args[0] == SESSION


def test_preemption_requires_tag_and_preserves_artifacts(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(
        clock,
        task=NS(id="low-task", name="train"),
        queue=NS(name="colab-p2", id="q2"),
        # Managed workers listen to every queue, including the blocked one.
        queues=[NS(name="colab-p2"), NS(name="colab-p0")],
    )
    queues = [
        _queue("colab-p0", [_entry(clock, "hot-task", 130)], "q0"),
        _queue("colab-p1"),
        _queue("colab-p2"),
    ]
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker],
        queues=queues,
        max_workers=1,
        enable_preemption=True,
    )
    api.tasks.get_by_id.return_value = NS(id="low-task", tags=["preemptible"])
    scaler.tick()
    api.tasks.stop.assert_called_once_with(task="low-task", status_reason=PREEMPT_REASON)
    api.tasks.reset.assert_called_once_with(
        task="low-task",
        clear_all=False,
        delete_external_artifacts=False,
        delete_output_models=False,
    )
    api.tasks.enqueue.assert_called_once_with(task="low-task", queue_name="colab-p2")
    cli.create_session.assert_not_called()
    cli.stop_session.assert_not_called()


def test_task_without_preemptible_tag_is_not_preempted(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(
        clock,
        task=NS(id="low-task"),
        queue=NS(name="colab-p2"),
    )
    queues = [_queue("colab-p0", [_entry(clock, "hot-task", 130)])]
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker],
        queues=queues,
        max_workers=1,
        enable_preemption=True,
    )
    api.tasks.get_by_id.return_value = NS(tags=["important"])
    scaler.tick()
    api.tasks.stop.assert_not_called()
    api.tasks.reset.assert_not_called()
    api.tasks.enqueue.assert_not_called()


def test_preemption_waits_for_threshold_and_can_scale_instead(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(clock, task=NS(id="low-task"), queue=NS(name="colab-p2"))
    queues = [_queue("colab-p0", [_entry(clock, "hot-task", 119)])]
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker],
        queues=queues,
        max_workers=1,
        enable_preemption=True,
    )
    scaler.tick()
    api.tasks.stop.assert_not_called()

    scaler.config.max_workers = 2
    queues[0].entries = [_entry(clock, "hot-task", 130)]
    scaler.tick()
    cli.create_session.assert_called_once()
    api.tasks.stop.assert_not_called()


def test_orphan_recovery_and_disappeared_session(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(tmp_path, clock, sessions=[_session()])
    scaler.state.sessions[SESSION] = {
        "created_at": clock.t - 400,
        "first_seen_at": clock.t - 400,
        "idle_since": None,
        "draining": False,
        "tier": "L4",
        "worker_id": WORKER_ID,
    }
    scaler.tick()
    cli.stop_session.assert_called_with(SESSION)

    cli.stop_session.reset_mock()
    scaler.state.sessions["cml-colab-t4-gone01"] = {
        "created_at": clock.t,
        "first_seen_at": clock.t,
        "idle_since": None,
        "draining": False,
    }
    cli.list_sessions.return_value = []
    scaler.tick()
    cli.stop_session.assert_not_called()
    assert "cml-colab-t4-gone01" not in scaler.state.sessions
    scaler.keepalive.stop.assert_any_call("cml-colab-t4-gone01")


def test_transient_listing_does_not_look_like_zero_sessions(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(tmp_path, clock, sessions=[_session()])
    scaler.state.sessions[SESSION] = {
        "created_at": clock.t - 1000,
        "first_seen_at": clock.t - 1000,
        "idle_since": clock.t - 1000,
        "draining": True,
    }
    cli.list_sessions.side_effect = ColabTransientError("SSLEOFError")
    actions = scaler.tick()
    assert actions == []
    cli.stop_session.assert_not_called()
    cli.create_session.assert_not_called()


def test_shutdown_does_not_stop_sessions(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(tmp_path, clock, sessions=[_session()])
    scaler.shutdown()
    cli.stop_session.assert_not_called()
    cli.create_session.assert_not_called()
    scaler.keepalive.stop_all.assert_called_once()


def test_dry_run_once_has_no_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path = tmp_path / "config.yaml"
    example = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    config_path.write_text(example, encoding="utf-8")
    clock = Clock()
    api = MagicMock()
    api.workers.get_all.return_value = []
    api.queues.get_all.return_value = [_queue("gpu-high-p0", [_entry(clock, "task-1", 30)])]
    fake_cli = MagicMock()
    fake_cli.list_sessions.return_value = []
    monkeypatch.setattr("clearml_colab_autoscaler.cli.make_api_client", lambda config: api)
    monkeypatch.setattr(
        "clearml_colab_autoscaler.driver.ColabCLI",
        lambda *args, **kwargs: fake_cli,
    )
    monkeypatch.setattr("clearml_colab_autoscaler.scaler.time.time", clock)
    caplog.set_level(logging.INFO, logger="clearml_colab_autoscaler")
    code = main(["--config", str(config_path), "--dry-run", "--once"])
    assert code == 0
    fake_cli.create_session.assert_not_called()
    fake_cli.stop_session.assert_not_called()
    api.tasks.stop.assert_not_called()
    api.tasks.reset.assert_not_called()
    api.tasks.enqueue.assert_not_called()
    assert "WOULD_SPIN_UP" in caplog.text
    assert "tick summary" in caplog.text


def _seed_session(scaler: ColabPoolScaler, clock: Clock, **overrides: object) -> None:
    record: dict[str, object] = {
        "created_at": clock.t - 3 * 3600,
        "first_seen_at": clock.t - 3 * 3600,
        "idle_since": None,
        "draining": False,
        "ever_online": True,
        "offline_since": None,
        "tier": "L4",
        "worker_id": WORKER_ID,
    }
    record.update(overrides)
    scaler.state.sessions[SESSION] = record


def test_transient_offline_does_not_kill_a_long_running_worker(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(tmp_path, clock, sessions=[_session()])
    _seed_session(scaler, clock)
    scaler.tick()
    cli.stop_session.assert_not_called()
    assert scaler.state.sessions[SESSION]["offline_since"] == clock.t
    clock.advance(121)
    scaler.tick()
    cli.stop_session.assert_not_called()
    assert scaler.state.sessions[SESSION]["created_at"] == clock.t - 3 * 3600 - 121


def test_sustained_offline_stops_after_boot_grace(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(tmp_path, clock, sessions=[_session()])
    _seed_session(scaler, clock, offline_since=clock.t - 301)
    scaler.tick()
    cli.stop_session.assert_called()
    assert cli.stop_session.call_args.args[0] == SESSION


def test_reconnect_resets_offline_since(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[_worker(clock)],
    )
    _seed_session(scaler, clock, offline_since=clock.t - 50)
    scaler.tick()
    cli.stop_session.assert_not_called()
    assert scaler.state.sessions[SESSION]["ever_online"] is True
    assert scaler.state.sessions[SESSION]["offline_since"] is None


def test_unverified_stop_keeps_session_state(tmp_path: Path) -> None:
    clock = Clock()
    created = clock.t - 400
    idle_since = clock.t - 1000
    scaler, cli, _api = make_scaler(tmp_path, clock, sessions=[_session()])
    _seed_session(
        scaler,
        clock,
        created_at=created,
        first_seen_at=created,
        idle_since=idle_since,
        draining=True,
        ever_online=False,
        offline_since=None,
    )
    cli.list_sessions.return_value = [_session()]
    scaler.tick()
    assert "SPIN_DOWN_UNVERIFIED" in _kinds(scaler)
    kept = scaler.state.sessions[SESSION]
    assert kept["created_at"] == created
    assert kept["draining"] is True
    assert kept["idle_since"] == idle_since
    cli.stop_session.assert_called()


def test_other_high_priority_idle_worker_does_not_block_preemption(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(clock, task=NS(id="low-task"), queue=NS(name="colab-p2", id="q2"))
    external = _worker(
        clock,
        worker_id="external-gpu-1:gpu0",
        queues=[NS(name="colab-p1", id="q1")],
    )
    queues = [
        _queue("colab-p0", [_entry(clock, "hot-task", 130)], "q0"),
        _queue("colab-p1", [], "q1"),
        _queue("colab-p2", [], "q2"),
    ]
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker, external],
        queues=queues,
        max_workers=1,
        enable_preemption=True,
        high_priority_queues=["colab-p0", "colab-p1"],
    )
    scaler.tick()
    api.tasks.stop.assert_called_once_with(task="low-task", status_reason=PREEMPT_REASON)
    cli.create_session.assert_not_called()
    cli.stop_session.assert_not_called()


def test_preemption_maps_queue_id_to_name(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(clock, task=NS(id="low-task"), queue=NS(id="q2"))
    queues = [
        _queue("colab-p0", [_entry(clock, "hot-task", 130)], "q0"),
        _queue("colab-p2", [], "q2"),
    ]
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker],
        queues=queues,
        max_workers=1,
        enable_preemption=True,
    )
    scaler.tick()
    api.tasks.enqueue.assert_called_once_with(task="low-task", queue_name="colab-p2")


def test_queue_supply_does_not_mix_unrelated_tiers(tmp_path: Path) -> None:
    clock = Clock()
    high_name = "cml-colab-g4-high01"
    high = _worker(
        clock,
        worker_id=f"cml-colab:gpu:G4:{high_name}",
        queues=[NS(name="gpu-high-p0"), NS(name="gpu-high-p1")],
    )
    api_queues = [
        _queue("gpu-high-p0"),
        _queue("gpu-low-p0", [_entry(clock, "low-task", 30)]),
    ]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(high_name, "G4")],
        workers=[high],
        queues=api_queues,
    )
    scaler.config.pools = legacy_pools(["gpu-high-p0", "gpu-low-p0"], {"gpu-low-p0": ["T4"]})
    scaler.tick()
    cli.create_session.assert_called_once()
    assert cli.create_session.call_args.args[1] == "T4"


def test_unrelated_pending_does_not_keep_an_idle_lane(tmp_path: Path) -> None:
    clock = Clock()
    high_name = "cml-colab-g4-high01"
    high = _worker(
        clock,
        worker_id=f"cml-colab:gpu:G4:{high_name}",
        queues=[NS(name="gpu-high-p0")],
    )
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(high_name, "G4")],
        workers=[high],
        queues=[_queue("gpu-high-p0"), _queue("gpu-low-p1", [_entry(clock, "low-task", 5)])],
    )
    scaler.config.pools = legacy_pools(["gpu-high-p0", "gpu-low-p1"], None)
    scaler.tick()
    cli.stop_session.assert_not_called()
    clock.advance(15 * 60 + 1)
    high.last_report_time = _aware(clock, 5)
    scaler.tick()
    cli.stop_session.assert_called()
    assert cli.stop_session.call_args.args[0] == high_name


def test_zero_idle_timeout_keeps_tier_warm_until_age_drain(tmp_path: Path) -> None:
    clock = Clock()
    worker = _worker(clock)
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session()],
        workers=[worker],
        queues=[_queue("colab-p0"), _queue("colab-p1"), _queue("colab-p2")],
        tier_idle_timeout_minutes={"L4": 0},
    )
    scaler.tick()
    clock.advance(20 * 60)
    worker.last_report_time = _aware(clock, 5)
    scaler.tick()
    cli.stop_session.assert_not_called()
    scaler.state.sessions[SESSION]["created_at"] = clock.t - (16 * 3600 + 5)
    scaler.tick()
    cli.stop_session.assert_called()


def test_gpu_upgrade_dry_run_has_no_side_effects(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4")],
        workers=[worker],
        queues=[_queue("gpu-low-p0")],
        enable_gpu_upgrade=True,
    )
    scaler.dry_run = True
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }
    api.tasks.get_by_id.return_value = NS(id="old-task", tags=["migratable"], status="in_progress")
    scaler.tick()
    assert "WOULD_UPGRADE" in _kinds(scaler)
    cli.create_session.assert_not_called()
    api.tasks.stop.assert_not_called()
    api.tasks.clone.assert_not_called()
    api.tasks.reset.assert_not_called()


def test_gpu_upgrade_reuses_idle_target_and_clones_without_reset(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    target = "cml-colab-l4-dst001"
    source_worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    target_worker = _worker(
        clock,
        worker_id=f"cml-colab:gpu:L4:{target}",
        queues=[NS(name="gpu-upgrade")],
    )
    status = {"old": "in_progress", "new": "queued"}
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4"), _session(target, "L4")],
        workers=[source_worker, target_worker],
        queues=[_queue("gpu-upgrade"), _queue("gpu-low-p0")],
        enable_gpu_upgrade=True,
    )
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }

    def get_by_id(task: str) -> NS:
        if task == "new-task":
            return NS(id=task, tags=["migratable"], status=status["new"])
        return NS(id=task, tags=["migratable"], status=status["old"])

    api.tasks.get_by_id.side_effect = get_by_id
    api.tasks.clone.return_value = NS(id="new-task")
    scaler.tick()
    api.tasks.stop.assert_called_once_with(task="old-task", status_reason="Upgrading GPU tier")
    api.tasks.clone.assert_not_called()
    cli.create_session.assert_not_called()

    # Stopped status alone is not enough: the worker still holds the task.
    status["old"] = "stopped"
    scaler.tick()
    api.tasks.clone.assert_not_called()
    assert scaler.state.migrations[source]["state"] == "STOPPING_SOURCE"

    source_worker.task = None
    listed = [_session(source, "T4"), _session(target, "L4")]

    def list_sessions() -> list[ColabSession]:
        if cli.stop_session.called:
            return []
        return listed

    cli.list_sessions.side_effect = list_sessions
    scaler.tick()
    api.tasks.clone.assert_called_once_with(task="old-task", new_task_parent="old-task")
    api.tasks.enqueue.assert_called_once_with(task="new-task", queue_name="gpu-upgrade")
    api.tasks.reset.assert_not_called()
    cli.stop_session.assert_not_called()

    status["new"] = "in_progress"
    target_worker.task = NS(id="new-task")
    scaler.tick()
    cli.stop_session.assert_called()
    assert cli.stop_session.call_args.args[0] == source
    assert source not in scaler.state.migrations


def test_completed_source_task_is_not_cloned(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    target = "cml-colab-l4-dst001"
    source_worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    target_worker = _worker(
        clock,
        worker_id=f"cml-colab:gpu:L4:{target}",
        queues=[NS(name="gpu-upgrade")],
    )
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4"), _session(target, "L4")],
        workers=[source_worker, target_worker],
        queues=[_queue("gpu-upgrade")],
        enable_gpu_upgrade=True,
    )
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }
    status = {"value": "in_progress"}
    api.tasks.get_by_id.side_effect = lambda task: NS(
        id=task,
        tags=["migratable"],
        status=status["value"],
    )
    scaler.tick()
    api.tasks.stop.assert_called_once()
    status["value"] = "completed"
    scaler.tick()
    api.tasks.clone.assert_not_called()
    assert source not in scaler.state.migrations


def test_external_worker_upgrade_reaches_cutover(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    source_worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    external = _worker(
        clock,
        worker_id="external-gpu-1:gpu0",
        queues=[NS(name="gpu-upgrade")],
    )
    status = {"old": "in_progress", "new": "queued"}
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4")],
        workers=[source_worker, external],
        queues=[_queue("gpu-upgrade"), _queue("gpu-low-p0")],
        enable_gpu_upgrade=True,
    )
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }

    def get_by_id(task: str) -> NS:
        current = status["new"] if task == "new-task" else status["old"]
        return NS(id=task, tags=["migratable"], status=current)

    api.tasks.get_by_id.side_effect = get_by_id
    api.tasks.clone.return_value = NS(id="new-task")
    scaler.tick()
    assert "UPGRADE_REUSE" in _kinds(scaler)
    cli.create_session.assert_not_called()

    status["old"] = "stopped"
    scaler.tick()
    api.tasks.clone.assert_not_called()
    assert scaler.state.migrations[source]["state"] == "STOPPING_SOURCE"

    source_worker.task = None
    listed = [_session(source, "T4")]

    def list_sessions() -> list[ColabSession]:
        if cli.stop_session.called:
            return []
        return listed

    cli.list_sessions.side_effect = list_sessions
    scaler.tick()
    api.tasks.clone.assert_called_once_with(task="old-task", new_task_parent="old-task")
    api.tasks.enqueue.assert_called_once_with(task="new-task", queue_name="gpu-upgrade")
    cli.stop_session.assert_not_called()

    status["new"] = "in_progress"
    external.task = NS(id="new-task")
    scaler.tick()
    assert "UPGRADE_CUTOVER" in _kinds(scaler)
    cli.stop_session.assert_called()
    assert cli.stop_session.call_args.args[0] == source
    assert source not in scaler.state.migrations


def test_cutover_ends_when_source_session_already_disappeared(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    external = _worker(clock, worker_id="external-gpu-1:gpu0", task=NS(id="new-task"))
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[external],
        queues=[_queue("gpu-upgrade")],
        enable_gpu_upgrade=True,
    )
    scaler.state.migrations[source] = {
        "state": "VERIFYING_TARGET",
        "source_session": source,
        "old_task_id": "old-task",
        "target_session": "external-gpu-1:gpu0",
        "new_task_id": "new-task",
        "started_at": clock.t,
        "verify_started_at": clock.t,
    }
    api.tasks.get_by_id.return_value = NS(id="new-task", status="in_progress", tags=["migratable"])
    scaler.tick()
    assert "UPGRADE_CUTOVER" in _kinds(scaler)
    cli.stop_session.assert_not_called()
    assert source not in scaler.state.migrations


def test_draining_worker_is_not_reused_and_upgrade_queue_is_prepended(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    draining = "cml-colab-l4-old001"
    source_worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    draining_worker = _worker(
        clock,
        worker_id=f"cml-colab:gpu:L4:{draining}",
        queues=[NS(name="gpu-upgrade")],
    )
    seen: dict[str, object] = {}

    def spin_up(resource: dict, worker_prefix: str, queue_name: str, task_id: str) -> str:
        seen["resource"] = resource
        return "cml-colab-l4-new001"

    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4"), _session(draining, "L4")],
        workers=[source_worker, draining_worker],
        queues=[_queue("gpu-upgrade")],
        enable_gpu_upgrade=True,
        max_workers=2,
    )
    scaler.state.sessions[draining] = {"draining": True, "tier": "L4"}
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }
    api.tasks.get_by_id.return_value = NS(id="old-task", tags=["migratable"], status="in_progress")
    scaler.config.pools = legacy_pools(["gpu-mid-p0"], {"gpu-mid-p0": ["L4"]})
    scaler.driver.spin_up_worker = spin_up  # type: ignore[method-assign]
    scaler.tick()
    resource = seen["resource"]
    assert isinstance(resource, dict)
    assert resource["tier_queues"]["L4"][0] == "gpu-upgrade"
    assert "gpu-mid-p0" in resource["tier_queues"]["L4"]
    assert resource["resource_name"] == "gpu"
    api.tasks.stop.assert_not_called()


def test_failed_upgrade_probe_leaves_the_source_running(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4")],
        workers=[worker],
        queues=[_queue("gpu-low-p0")],
        enable_gpu_upgrade=True,
    )
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }
    api.tasks.get_by_id.return_value = NS(id="old-task", tags=["migratable"], status="in_progress")
    cli.create_session.side_effect = RuntimeError("HTTP 503")
    scaler.tick()
    api.tasks.stop.assert_not_called()
    api.tasks.clone.assert_not_called()
    assert source not in scaler.state.migrations


def test_negative_tier_idle_timeout_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "pools:\n  - name: main\n    queues: [q]\n    tiers: [L4]\n    idle_timeout_minutes: -1\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="idle_timeout_minutes"):
        load_config(path, environ={})


def test_sigterm_does_not_request_session_stop() -> None:
    import os
    import signal
    import threading

    stop = threading.Event()
    previous = install_signal_handlers(stop)
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.is_set()
    finally:
        restore_signal_handlers(previous)


def test_compose_snippet_pulls_prebuilt_image() -> None:
    text = (ROOT / "deploy" / "compose.colab-scaler.yaml").read_text(encoding="utf-8")
    assert "image: ghcr.io/rxho/clearml-colab-autoscaler:latest" in text
    assert "./config/colab-autoscaler.yaml:/config/config.yaml:ro" in text
    assert "./config/gcloud:/root/.config/gcloud:ro" in text
    assert "./data/colab-cli:/root/.config/colab-cli" in text
    assert "./data/colab-autoscaler:/var/lib/clearml-colab-autoscaler" in text
    assert "restart: unless-stopped" in text
    assert "stop_grace_period: 30s" in text
    assert "networks:" in text
    assert "- backend" in text
    assert "depends_on: [apiserver]" in text
    assert "backend" in text
    assert "./colab-autoscaler:/app:ro" not in text
    assert "./data/uv-cache:/root/.cache/uv" not in text
    assert "working_dir:" not in text
    assert "UV_" not in text
    assert "bash" not in text
    assert "build:" not in text


def test_dockerfile_and_ci_workflow_are_publishable() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    workflow = (ROOT / ".github" / "workflows" / "ci-docker.yml").read_text(encoding="utf-8")
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "ghcr.io/astral-sh/uv:python3.12-bookworm-slim" in dockerfile
    assert 'uv tool install "google-colab-cli>=0.8.0,<0.9.0"' in dockerfile
    assert "uv sync --no-dev --no-editable" in dockerfile
    assert "COPY uv.lock" not in dockerfile
    assert 'ENTRYPOINT ["clearml-colab-autoscaler"]' in dockerfile
    assert 'CMD ["--config", "/config/config.yaml"]' in dockerfile
    assert "org.opencontainers.image.source" in dockerfile
    assert "https://github.com/rxho/clearml-colab-autoscaler" in dockerfile
    assert "branches: [main]" in workflow
    assert 'tags: ["v*"]' in workflow
    assert "pull_request:" in workflow
    assert "workflow_dispatch:" in workflow
    assert "astral-sh/setup-uv@v5" in workflow
    # Every supported interpreter runs lint, format, type-check, and coverage.
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in workflow
    assert "CUDA_VISIBLE_DEVICES='' uv sync --python" in workflow
    assert "ruff check src tests examples" in workflow
    assert "ruff format --check src tests examples" in workflow
    assert "mypy src" in workflow
    python = "${{ matrix.python-version }}"
    assert f"CUDA_VISIBLE_DEVICES='' uv run --python {python} pytest -v" in workflow
    assert (
        "--cov=clearml_colab_autoscaler --cov-report=term-missing --cov-fail-under=85" in workflow
    )
    # A pull request builds one platform and never pushes or logs in.
    assert "push: ${{ github.event_name != 'pull_request' }}" in workflow
    platforms = (
        "platforms: ${{ github.event_name == 'pull_request' && "
        "'linux/amd64' || 'linux/amd64,linux/arm64' }}"
    )
    assert platforms in workflow
    assert "if: github.event_name != 'pull_request'" in workflow
    assert "packages: write" in workflow
    # The Dockerfile's healthcheck uses the same endpoint the server exposes.
    assert "HEALTHCHECK" in dockerfile
    assert "colab-scaler-healthcheck" in dockerfile
    assert "ghcr.io/${{ github.repository }}" in workflow
    assert "type=sha,prefix=sha-,format=short" in workflow
    assert "docker/build-push-action@v6" in workflow
    for excluded in (".git", ".venv", "tests", "uv.lock", "config.yaml"):
        assert excluded in ignore


def test_failed_high_tier_does_not_starve_mid_tier(tmp_path: Path) -> None:
    clock = Clock()
    high = "gpu-high-p1"
    mid = "gpu-mid-p1"
    api_queues = [
        _queue(high, [_entry(clock, "task-high", 40)]),
        _queue(mid, [_entry(clock, "task-mid", 40)]),
    ]
    scaler, cli, _api = make_scaler(tmp_path, clock, queues=api_queues, max_workers=2)
    scaler.config.pools = legacy_pools(
        [high, mid],
        {
            high: ["G4", "A100", "H100"],
            mid: ["L4"],
        },
    )

    def create_session(name: str, tier: str, high_mem: bool = False) -> NS:
        if tier.upper() in {"G4", "A100", "H100"}:
            raise ColabAllocationError("HTTP 503")
        return NS(returncode=0)

    cli.create_session.side_effect = create_session
    scaler.tick()
    assert "SPIN_UP_FAILED" in _kinds(scaler)
    assert "SPIN_UP" in _kinds(scaler)
    assert any(call.args[1] == "L4" for call in cli.create_session.call_args_list)
    assert scaler.state.lane_backoff["G4,A100,H100"]["consecutive_alloc_failures"] == 1
    assert scaler.state.lane_backoff["L4"]["consecutive_alloc_failures"] == 0

    cooled = tmp_path / "cooled"
    cooled.mkdir()
    clock2 = Clock()
    cooled_queues = [
        _queue(high, [_entry(clock2, "task-high", 40)]),
        _queue(mid, [_entry(clock2, "task-mid", 40)]),
    ]
    scaler2, cli2, _api2 = make_scaler(cooled, clock2, queues=cooled_queues, max_workers=2)
    scaler2.config.pools = legacy_pools(
        [high, mid],
        {
            high: ["G4", "A100", "H100"],
            mid: ["L4"],
        },
    )
    scaler2.state.lane_backoff["G4,A100,H100"] = {
        "last_spin_attempt_at": clock2.t,
        "consecutive_alloc_failures": 4,
        "last_attempt_transient": False,
    }
    scaler2.tick()
    assert "SKIP_COOLDOWN" in _kinds(scaler2)
    assert "SPIN_UP" in _kinds(scaler2)
    assert all(call.args[1] == "L4" for call in cli2.create_session.call_args_list)


def test_backoff_is_capped_by_max_alloc_backoff_seconds(tmp_path: Path) -> None:
    clock = Clock()
    legacy = {
        "consecutive_alloc_failures": 12,
        "last_spin_attempt_at": clock.t,
    }
    payload = '{"consecutive_alloc_failures": 12, "last_spin_attempt_at": ' + str(clock.t) + "}\n"
    (tmp_path / "state.json").write_text(payload, encoding="utf-8")
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 30)])]
    scaler, cli, _api = make_scaler(tmp_path, clock, queues=queues)
    assert scaler.config.max_alloc_backoff_seconds == 120.0
    assert scaler.state.lane_backoff == {}
    assert scaler.state.consecutive_alloc_failures == legacy["consecutive_alloc_failures"]
    lane = "G4,A100,H100"
    for failures, expected in [(1, 30.0), (2, 60.0), (3, 120.0), (10, 120.0)]:
        scaler.state.lane_backoff[lane] = {
            "last_spin_attempt_at": clock.t,
            "consecutive_alloc_failures": failures,
            "last_attempt_transient": False,
        }
        assert scaler._lane_cooldown_remaining(lane, clock.t) == expected
    remaining = scaler._lane_cooldown_remaining(lane, clock.t)
    assert remaining < 900
    scaler.state.lane_backoff.clear()
    scaler.tick()
    assert "SPIN_UP" in _kinds(scaler)
    assert "SKIP_COOLDOWN" not in _kinds(scaler)
    cli.create_session.assert_called()


def test_low_balance_guard_blocks_spin_up_and_high_tier_guard_preserves_mid_low(
    tmp_path: Path,
) -> None:
    clock = Clock()
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 30)])]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        queues=queues,
        min_cu_balance=100.0,
        enable_monitor=False,
    )
    scaler.state.last_usage = {
        "balance": 50.0,
        "usage_rate": 6.0,
        "active_assignments": 1,
        "fetched_at": clock.t,
    }
    scaler.tick()
    assert "SKIP_LOW_BALANCE" in _kinds(scaler)
    cli.create_session.assert_not_called()

    clock2 = Clock()
    api_queues = [
        _queue("gpu-high-p1", [_entry(clock2, "task-high", 40)]),
        _queue("gpu-mid-p1", [_entry(clock2, "task-mid", 40)]),
    ]
    scaler2, cli2, _api2 = make_scaler(
        tmp_path / "high",
        clock2,
        queues=api_queues,
        high_tier_min_cu_balance=100.0,
        max_workers=2,
        enable_monitor=False,
    )
    scaler2.config.pools = legacy_pools(
        ["gpu-high-p1", "gpu-mid-p1"],
        {
            "gpu-high-p1": ["G4", "A100", "H100"],
            "gpu-mid-p1": ["L4"],
        },
    )
    scaler2.state.last_usage = {
        "balance": 50.0,
        "usage_rate": 6.0,
        "active_assignments": 1,
        "fetched_at": clock2.t,
    }
    scaler2.tick()
    assert _kinds(scaler2).count("SKIP_LOW_BALANCE") == 1
    assert "SPIN_UP" in _kinds(scaler2)
    assert cli2.create_session.call_args.args[1] == "L4"

    clock3 = Clock()
    api_queues3 = [_queue("colab-p0", [_entry(clock3, "task-1", 30)])]
    scaler3, cli3, _api3 = make_scaler(
        tmp_path / "mixed",
        clock3,
        queues=api_queues3,
        high_tier_min_cu_balance=100.0,
        enable_monitor=False,
    )
    scaler3.config.pools = legacy_pools(["colab-p0"], {"colab-p0": ["G4", "L4"]})
    scaler3.state.last_usage = {
        "balance": 50.0,
        "usage_rate": 6.0,
        "active_assignments": 1,
        "fetched_at": clock3.t,
    }
    scaler3.tick()
    assert "SPIN_UP" in _kinds(scaler3)
    assert cli3.create_session.call_args.args[1] == "L4"


def test_monitor_survives_legacy_state_and_usage_errors(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = Clock()
    (tmp_path / "state.json").write_text(
        '{"consecutive_alloc_failures": 2, "sessions": {}}',
        encoding="utf-8",
    )
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 30)])]
    scaler, cli, _api = make_scaler(tmp_path, clock, queues=queues, enable_monitor=True)
    assert scaler.state.monitor_task_id is None
    assert scaler.state.monitor_step == 0
    assert scaler.state.last_usage is None
    assert scaler.state.underutil_since == {}
    assert scaler.state.telemetry == {}

    cli.get_usage.side_effect = ColabTransientError("SSLEOFError")
    caplog.set_level(logging.WARNING, logger="clearml_colab_autoscaler")
    actions = scaler.tick()
    assert "SPIN_UP" in [action.kind for action in actions]
    assert scaler.state.last_usage is None
    assert scaler.state.last_monitor_at == clock.t
    assert "colab usage fetch failed" in caplog.text
    assert scaler.state.telemetry.get("pool") is not None


def test_transient_ssl_error_on_create_does_not_escalate_backoff(tmp_path: Path) -> None:
    clock = Clock()
    queues = [_queue("colab-p0", [_entry(clock, "task-1", 30)])]
    scaler, cli, _api = make_scaler(tmp_path, clock, queues=queues)
    cli.create_session.side_effect = ColabTransientError("SSLEOFError: eof")
    scaler.tick()
    assert "SPIN_UP_ABORTED" in _kinds(scaler)
    lane = "L4,G4,T4"
    record = scaler.state.lane_backoff[lane]
    assert record["consecutive_alloc_failures"] == 0
    assert record["last_attempt_transient"] is True
    assert scaler._lane_cooldown_remaining(lane, clock.t) == scaler.config.spin_up_cooldown_seconds


def test_upgrade_clone_restores_org_pip_and_logs_parent_artifacts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    target = "cml-colab-l4-dst001"
    source_worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    target_worker = _worker(
        clock,
        worker_id=f"cml-colab:gpu:L4:{target}",
        queues=[NS(name="gpu-upgrade")],
    )
    org_pip = "torch==2.0\nnumpy<2\npandas\nscipy\npyyaml"
    agent_pip = "\n".join(f"dbus-python=={index}.0" for index in range(500))
    status = {"old": "in_progress", "new": "queued"}
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4"), _session(target, "L4")],
        workers=[source_worker, target_worker],
        queues=[_queue("gpu-upgrade"), _queue("gpu-low-p0")],
        enable_gpu_upgrade=True,
    )
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }

    def get_by_id(task: str) -> NS:
        if task == "new-task":
            return NS(id=task, tags=["migratable"], status=status["new"])
        return NS(
            id=task,
            tags=["migratable"],
            status=status["old"],
            script=NS(requirements=NS(org_pip=org_pip, pip=agent_pip)),
            execution=NS(artifacts=[NS(key="latest_checkpoint")]),
        )

    api.tasks.get_by_id.side_effect = get_by_id
    api.tasks.clone.return_value = NS(id="new-task")
    caplog.set_level(logging.INFO, logger="clearml_colab_autoscaler")
    scaler.tick()
    api.tasks.stop.assert_called_once_with(task="old-task", status_reason="Upgrading GPU tier")

    status["old"] = "stopped"
    source_worker.task = None
    scaler.tick()
    api.tasks.clone.assert_called_once_with(task="old-task", new_task_parent="old-task")
    api.tasks.set_requirements.assert_called_once_with(
        task="new-task",
        requirements={"pip": org_pip, "org_pip": org_pip},
    )
    set_index = next(
        index for index, entry in enumerate(api.mock_calls) if entry[0] == "tasks.set_requirements"
    )
    enqueue_index = next(
        index for index, entry in enumerate(api.mock_calls) if entry[0] == "tasks.enqueue"
    )
    assert set_index < enqueue_index
    assert agent_pip not in str(api.tasks.set_requirements.call_args)
    assert "UPGRADE_ENQUEUED" in _kinds(scaler)
    assert scaler.state.migrations[source]["parent_artifacts"] == ["latest_checkpoint"]
    assert "restored 5 original pip requirement lines on upgraded task new-task" in caplog.text
    assert "parent task old-task artifacts: latest_checkpoint" in caplog.text


def test_upgrade_waits_until_source_worker_releases_task_even_if_stopped(
    tmp_path: Path,
) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    target = "cml-colab-l4-dst001"
    source_worker = _worker(clock, worker_id=f"cml-colab:gpu:T4:{source}", task=NS(id="old-task"))
    target_worker = _worker(
        clock,
        worker_id=f"cml-colab:gpu:L4:{target}",
        queues=[NS(name="gpu-upgrade")],
    )
    status = {"old": "in_progress", "new": "queued"}
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4"), _session(target, "L4")],
        workers=[source_worker, target_worker],
        queues=[_queue("gpu-upgrade"), _queue("gpu-low-p0")],
        enable_gpu_upgrade=True,
    )
    scaler.state.task_observations[source] = {
        "task_id": "old-task",
        "task_started_at": clock.t - 300,
    }

    def get_by_id(task: str) -> NS:
        current = status["new"] if task == "new-task" else status["old"]
        return NS(id=task, tags=["migratable"], status=current)

    api.tasks.get_by_id.side_effect = get_by_id
    api.tasks.clone.return_value = NS(id="new-task")
    scaler.tick()
    api.tasks.stop.assert_called_once()

    status["old"] = "stopped"
    scaler.tick()
    api.tasks.clone.assert_not_called()
    api.tasks.enqueue.assert_not_called()
    assert scaler.state.migrations[source]["state"] == "STOPPING_SOURCE"

    source_worker.task = None
    scaler.tick()
    api.tasks.clone.assert_called_once_with(task="old-task", new_task_parent="old-task")
    api.tasks.enqueue.assert_called_once_with(task="new-task", queue_name="gpu-upgrade")


def test_upgrade_logs_warning_when_parent_has_no_artifacts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = Clock()
    source = "cml-colab-t4-src001"
    target = "cml-colab-l4-dst001"
    target_worker = _worker(
        clock,
        worker_id=f"cml-colab:gpu:L4:{target}",
        queues=[NS(name="gpu-upgrade")],
    )
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(target, "L4")],
        workers=[target_worker],
        queues=[_queue("gpu-upgrade")],
        enable_gpu_upgrade=True,
    )
    scaler.state.migrations[source] = {
        "state": "STOPPING_SOURCE",
        "source_session": source,
        "old_task_id": "old-task",
        "target_session": target,
        "new_task_id": None,
        "started_at": clock.t,
        "stop_requested_at": clock.t,
    }
    api.tasks.get_by_id.return_value = NS(
        id="old-task",
        status="stopped",
        tags=["migratable"],
        script=NS(requirements={}),
        execution=NS(artifacts=[]),
    )
    api.tasks.clone.return_value = NS(id="new-task")
    caplog.set_level(logging.WARNING, logger="clearml_colab_autoscaler")
    scaler.tick()
    api.tasks.clone.assert_called_once_with(task="old-task", new_task_parent="old-task")
    api.tasks.set_requirements.assert_not_called()
    assert "UPGRADE_ENQUEUED" in _kinds(scaler)
    assert scaler.state.migrations[source]["parent_artifacts"] == []
    assert "stopped without artifacts" in caplog.text


def test_slow_spin_up_records_post_call_cooldown_timestamp(tmp_path: Path) -> None:
    clock = Clock()
    high = "gpu-high-p1"
    mid = "gpu-mid-p1"
    api_queues = [
        _queue(high, [_entry(clock, "task-high", 40)]),
        _queue(mid, [_entry(clock, "task-mid", 40)]),
    ]
    scaler, cli, _api = make_scaler(tmp_path, clock, queues=api_queues, max_workers=2)
    scaler.config.pools = legacy_pools(
        [high, mid],
        {
            high: ["G4", "A100", "H100"],
            mid: ["L4"],
        },
    )
    mid_should_succeed = False

    def create_session(name: str, tier: str, high_mem: bool = False) -> NS:
        clock.advance(34.0)
        if tier.upper() == "L4" and mid_should_succeed:
            return NS(returncode=0)
        raise ColabAllocationError("HTTP 503")

    cli.create_session.side_effect = create_session

    # Tick 1: High takes 3*34=102s and fails; Mid takes 34s (to +136s) and fails.
    t0 = clock.t
    scaler.tick()
    assert scaler.state.lane_backoff["G4,A100,H100"]["last_spin_attempt_at"] == t0 + 102.0
    assert scaler.state.lane_backoff["L4"]["last_spin_attempt_at"] == t0 + 136.0

    # Tick 2 (+5s -> t0+141): High 30s cooldown (t0+132) expired, so High tries again
    # (takes 102s -> t0+243, failures=2 -> 60s cooldown until t0+303).
    # Mid checks real clock t0+243 (> t0+166) and succeeds immediately without waiting.
    clock.advance(5.0)
    mid_should_succeed = True
    scaler.tick()
    assert scaler.state.lane_backoff["G4,A100,H100"]["consecutive_alloc_failures"] == 2
    assert scaler.state.lane_backoff["G4,A100,H100"]["last_spin_attempt_at"] == t0 + 243.0
    assert "SPIN_UP" in _kinds(scaler)

    # Tick 3 (+5s -> t0+282): High is genuinely still in 60s cooldown (expires t0+303).
    clock.advance(5.0)
    cli.create_session.reset_mock()
    scaler.tick()
    assert "SKIP_COOLDOWN" in _kinds(scaler)
    assert cli.create_session.call_count == 0


def test_drain_stop_recovers_task_dequeued_during_shutdown_race(tmp_path: Path) -> None:
    clock = Clock()
    session = "cml-colab-l4-race01"
    worker_id = f"cml-colab:gpu:L4:{session}"
    idle = _worker(clock, worker_id=worker_id)
    org_pip = "torch==2.0\nnumpy<2\npandas\nscipy\npyyaml"
    agent_pip = "\n".join(f"dbus-python=={index}.0" for index in range(500))
    orphan = NS(
        id="orphan-task",
        name="orphan",
        status="in_progress",
        last_worker=worker_id,
        execution=NS(queue="queue-mid-1"),
        script=NS(requirements=NS(org_pip=org_pip, pip=agent_pip)),
        started=_aware(clock, 5),
    )

    def tasks_get_all(**kwargs: object) -> NS:
        if "status" in kwargs:
            return NS(tasks=[orphan])
        return NS(tasks=[])

    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(session, "L4")],
        workers=[idle],
        queues=[_queue("gpu-mid-p1", [], "queue-mid-1")],
        enable_monitor=False,
    )
    scaler.state.sessions[session] = {
        "created_at": clock.t - 2 * 3600,
        "first_seen_at": clock.t - 2 * 3600,
        "idle_since": clock.t - 3600,
        "draining": True,
        "ever_online": True,
        "offline_since": None,
        "tier": "L4",
        "worker_id": worker_id,
        "queues": ["gpu-mid-p1"],
    }
    api.tasks.get_all.side_effect = tasks_get_all
    listed = [_session(session, "L4")]

    def list_sessions() -> list[ColabSession]:
        if cli.stop_session.called:
            return []
        return listed

    cli.list_sessions.side_effect = list_sessions
    scaler.tick()

    cli.stop_session.assert_called_once_with(session)
    api.tasks.get_all.assert_called_once()
    api.tasks.stop.assert_called_once_with(
        task="orphan-task",
        force=True,
        status_reason="Recovered from worker shutdown race",
    )
    api.tasks.reset.assert_called_once_with(task="orphan-task", force=True, clear_all=False)
    api.tasks.set_requirements.assert_called_once_with(
        task="orphan-task",
        requirements={"pip": org_pip, "org_pip": org_pip},
    )
    api.tasks.enqueue.assert_called_once_with(task="orphan-task", queue_name="gpu-mid-p1")
    kinds = [
        entry[0]
        for entry in api.mock_calls
        if entry[0] in {"tasks.stop", "tasks.reset", "tasks.set_requirements", "tasks.enqueue"}
    ]
    assert kinds == ["tasks.stop", "tasks.reset", "tasks.set_requirements", "tasks.enqueue"]
    assert agent_pip not in str(api.tasks.set_requirements.call_args)
    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)
    action = next(a for a in scaler.last_actions if a.kind == "RECOVER_ORPHAN_TASK")
    assert action.session_name == session
    assert action.task_id == "orphan-task"
    assert action.queue == "gpu-mid-p1"
    entry = scaler.state.recently_stopped_workers[worker_id]
    assert entry["session_name"] == session
    assert entry["queues"] == ["gpu-mid-p1"]


def test_recently_stopped_worker_tracking_expires_after_window(tmp_path: Path) -> None:
    clock = Clock()
    session = "cml-colab-t4-old01"
    worker_id = f"cml-colab:gpu:T4:{session}"
    orphan = NS(
        id="orphan-task",
        name="orphan",
        status="in_progress",
        last_worker=worker_id,
        execution=NS(queue=""),
        script=NS(requirements=NS(org_pip="", pip="")),
        started=_aware(clock, 5),
    )

    class EntityList:
        def __init__(self, items: list[object]) -> None:
            self._items = items

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(self._items)

    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=[],
        enable_monitor=False,
    )
    api.tasks.get_all.side_effect = lambda **kwargs: NS(tasks=EntityList([orphan]))

    scaler.state.recently_stopped_workers[worker_id] = {
        "session_name": session,
        "stopped_at": clock.t - 91.0,
        "queues": ["colab-p0"],
    }
    # The expired window is dropped. The one query is the throttled ghost
    # sweep at the end of the tick, which only starts the grace clock.
    scaler.tick()
    assert api.tasks.get_all.call_count == 1
    assert worker_id not in scaler.state.recently_stopped_workers
    assert "RECOVER_ORPHAN_TASK" not in _kinds(scaler)

    scaler.state.recently_stopped_workers[worker_id] = {
        "session_name": session,
        "stopped_at": clock.t - 10.0,
        "queues": ["colab-p0"],
    }
    scaler.tick()
    # One query for the fresh window, plus the throttled ghost sweep at the
    # end of the tick (no stop happened, so nothing else queried).
    assert api.tasks.get_all.call_count == 2
    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)
    api.tasks.enqueue.assert_called_once_with(task="orphan-task", queue_name="colab-p0")
    api.tasks.set_requirements.assert_not_called()

    api.tasks.get_all.reset_mock()
    api.tasks.enqueue.reset_mock()
    clock.advance(120)
    scaler.tick()
    # The recovered task is remembered, so later scans never touch it again.
    assert "RECOVER_ORPHAN_TASK" not in _kinds(scaler)
    api.tasks.enqueue.assert_not_called()
    assert worker_id not in scaler.state.recently_stopped_workers


def test_gpu_lane_failure_does_not_block_tpu_spin_up(tmp_path: Path) -> None:
    clock = Clock()
    api_queues = [
        _queue("gpu-mid-p1", [_entry(clock, "g-task", 40)]),
        _queue("tpu-p1", [_entry(clock, "t-task", 40)]),
    ]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session("cml-colab-l4-g1", "L4")],
        workers=[],
        queues=api_queues,
        max_workers=2,
        enable_monitor=False,
    )
    # Seed an aged record so the listed L4 session is not treated as freshly
    # booting (which would cover demand on every configured queue for one
    # boot_grace window). ever_online + offline_since=None keeps orphan
    # recovery out of this scenario.
    scaler.state.sessions["cml-colab-l4-g1"] = {
        "created_at": clock.t - 3600,
        "first_seen_at": clock.t - 3600,
        "idle_since": None,
        "draining": False,
        "ever_online": True,
        "offline_since": None,
        "tier": "L4",
        "worker_id": "cml-colab:gpu:L4:cml-colab-l4-g1",
        "queues": ["gpu-mid-p1"],
    }
    scaler.config.pools = legacy_pools(
        ["gpu-mid-p1", "tpu-p1"],
        {
            "gpu-mid-p1": ["L4"],
            "tpu-p1": ["V5E1"],
        },
    )

    def create_session(name: str, tier: str, high_mem: bool = False) -> NS:
        if tier == "L4":
            raise ColabAllocationError("HTTP 412")
        return NS(returncode=0)

    cli.create_session.side_effect = create_session
    scaler.tick()
    assert "SPIN_UP_FAILED" in _kinds(scaler)
    assert "SPIN_UP" in _kinds(scaler)  # 1 GPU (existing) + 1 TPU = 2 slots
    assert any(call.args[1] == "V5E1" for call in cli.create_session.call_args_list)
    assert scaler.state.lane_backoff["L4"]["consecutive_alloc_failures"] == 1
    assert scaler.state.lane_backoff["V5E1"]["consecutive_alloc_failures"] == 0


def test_preemption_never_crosses_accelerator_family(tmp_path: Path) -> None:
    clock = Clock()
    tpu_worker = _worker(
        clock,
        worker_id="cml-colab:tpu:V5E1:cml-colab-v5e1-x1",
        task=NS(id="gpu-task"),
        queues=[NS(name="gpu-low-p1")],
    )
    queues = [
        _queue("tpu-p0", [_entry(clock, "tpu-hot", 200)]),
        _queue("gpu-low-p1"),
    ]
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session("cml-colab-v5e1-x1", "V5E1")],
        workers=[tpu_worker],
        queues=queues,
        max_workers=1,
        enable_preemption=True,
        enable_monitor=False,
        high_priority_queues=["tpu-p0"],
        preemptible_queues=["gpu-low-p1"],
    )
    api.tasks.get_by_id.return_value = NS(id="gpu-task", tags=["preemptible"])
    scaler.tick()
    assert "PREEMPT" not in _kinds(scaler)
    api.tasks.stop.assert_not_called()

    gpu_worker = _worker(
        clock,
        worker_id="cml-colab:gpu:T4:cml-colab-t4-x2",
        task=NS(id="tpu-task"),
        queues=[NS(name="tpu-p0")],
    )
    queues = [
        _queue("gpu-high-p0", [_entry(clock, "gpu-hot", 200)]),
        _queue("tpu-p0"),
    ]
    scaler2, _cli2, api2 = make_scaler(
        tmp_path / "reverse",
        clock,
        sessions=[_session("cml-colab-t4-x2", "T4")],
        workers=[gpu_worker],
        queues=queues,
        max_workers=1,
        enable_preemption=True,
        enable_monitor=False,
        high_priority_queues=["gpu-high-p0"],
        preemptible_queues=["tpu-p0"],
    )
    api2.tasks.get_by_id.return_value = NS(id="tpu-task", tags=["preemptible"])
    scaler2.tick()
    assert "PREEMPT" not in _kinds(scaler2)
    api2.tasks.stop.assert_not_called()


def _seed_lost_worker(scaler: ColabPoolScaler, clock: Clock, session: str, worker_id: str) -> None:
    scaler.state.sessions[session] = {
        "created_at": clock.t - 3600,
        "first_seen_at": clock.t - 3600,
        "idle_since": None,
        "draining": False,
        "ever_online": True,
        "offline_since": None,
        "tier": "L4",
        "worker_id": worker_id,
        "queues": ["colab-p2"],
    }


def test_session_gone_eviction_clones_task_with_artifacts(tmp_path: Path) -> None:
    clock = Clock()
    session = "cml-colab-l4-gone1"
    worker_id = f"cml-colab:gpu:L4:{session}"
    orphan = NS(
        id="artifact-task",
        name="train",
        status="in_progress",
        last_worker=worker_id,
        last_iteration=7,
        execution=NS(queue="colab-p2", artifacts=[NS(key="ckpt")]),
        script=NS(requirements=NS(org_pip="torch==2.0\nnumpy", pip="dbus-python\n" * 500)),
        started=_aware(clock, 30),
    )
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=[_queue("colab-p2")],
        enable_monitor=False,
    )
    _seed_lost_worker(scaler, clock, session, worker_id)
    api.tasks.get_all.side_effect = lambda **kwargs: NS(tasks=[orphan])
    api.tasks.clone.return_value = NS(id="clone-1")
    scaler.tick()

    assert "SESSION_GONE" in _kinds(scaler)
    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)
    api.tasks.stop.assert_called_once_with(
        task="artifact-task",
        force=True,
        status_reason="Recovered from worker loss; cloned to preserve artifacts",
    )
    api.tasks.clone.assert_called_once_with(
        task="artifact-task",
        new_task_parent="artifact-task",
    )
    api.tasks.reset.assert_not_called()  # artifacts must never be wiped
    api.tasks.set_requirements.assert_called_once_with(
        task="clone-1",
        requirements={"pip": "torch==2.0\nnumpy", "org_pip": "torch==2.0\nnumpy"},
    )
    api.tasks.enqueue.assert_called_once_with(task="clone-1", queue_name="colab-p2")
    action = next(a for a in scaler.last_actions if a.kind == "RECOVER_ORPHAN_TASK")
    assert action.task_id == "clone-1"
    assert scaler.state.recovered_orphans["artifact-task"]["new_task_id"] == "clone-1"

    # Idempotent: the same orphan is never cloned twice.
    api.tasks.clone.reset_mock()
    scaler._recover_stopped_worker_tasks({"colab-p2": _queue("colab-p2")}, clock.t + 5)
    api.tasks.clone.assert_not_called()
    # ...and the idempotency marker survives a state reload.
    from clearml_colab_autoscaler.scaler import ScalerState

    fresh = ScalerState(scaler.state.path)
    fresh.load()
    assert fresh.recovered_orphans["artifact-task"]["new_task_id"] == "clone-1"


def test_orphan_recovery_always_clone_mode(tmp_path: Path) -> None:
    clock = Clock()
    session = "cml-colab-l4-gone2"
    worker_id = f"cml-colab:gpu:L4:{session}"
    orphan = NS(
        id="bare-task",
        name="train",
        status="in_progress",
        last_worker=worker_id,
        last_iteration=0,
        execution=NS(queue="colab-p2", artifacts=[]),
        script=NS(requirements={}),
        started=_aware(clock, 5),
    )
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=[_queue("colab-p2")],
        enable_monitor=False,
        orphan_recovery_mode="always_clone",
    )
    _seed_lost_worker(scaler, clock, session, worker_id)
    api.tasks.get_all.side_effect = lambda **kwargs: NS(tasks=[orphan])
    scaler.tick()
    api.tasks.clone.assert_called_once_with(task="bare-task", new_task_parent="bare-task")
    api.tasks.reset.assert_not_called()
    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)


def _async_scaler(
    tmp_path: Path,
    clock: Clock,
    *,
    queues: list[str],
    qtf: dict[str, list[str]],
    max_workers: int = 5,
) -> tuple[ColabPoolScaler, MagicMock]:
    entries = [
        _queue(name, [_entry(clock, f"task-{index}", 40)]) for index, name in enumerate(queues)
    ]
    scaler, _cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=entries,
        max_workers=max_workers,
        enable_monitor=False,
        async_spin_up=True,
    )
    scaler.config.pools = legacy_pools(queues, qtf)
    fake = MagicMock()
    scaler.driver = fake
    fake.list_all_sessions.return_value = []
    fake.reap_delayed_orphans.return_value = []
    return scaler, fake


def _join_inflight(scaler: ColabPoolScaler) -> None:
    with scaler._inflight_lock:
        threads = [handle.thread for handle in scaler._inflight.values()]
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_async_slow_gpu_does_not_block_tpu_lane(tmp_path: Path) -> None:
    clock = Clock()
    scaler, driver = _async_scaler(
        tmp_path,
        clock,
        queues=["gpu-mid-p1", "tpu-p1"],
        qtf={"gpu-mid-p1": ["L4"], "tpu-p1": ["V5E1"]},
    )
    gpu_started = threading.Event()
    release_gpu = threading.Event()

    def spin_up_worker(*, queue_name: str, **kwargs: object) -> str | None:
        if queue_name == "gpu-mid-p1":
            gpu_started.set()
            assert release_gpu.wait(timeout=5)
            raise ColabAllocationError("HTTP 503")
        return "tpu-created"

    driver.spin_up_worker.side_effect = spin_up_worker
    driver.session_metadata.return_value = {
        "session_name": "tpu-created",
        "tier": "V5E1",
        "queues": ["tpu-p1"],
        "worker_id": "cml-colab:tpu:V5E1:tpu-created",
    }
    scaler.tick()
    assert gpu_started.wait(timeout=5)
    assert _kinds(scaler).count("SPIN_UP_STARTED") == 2
    assert scaler.inflight_lanes() == {"L4"}
    scaler.tick()
    assert "SPIN_UP" in _kinds(scaler)
    assert "SPIN_UP_IN_FLIGHT" in _kinds(scaler)
    assert driver.spin_up_worker.call_count == 2
    release_gpu.set()
    _join_inflight(scaler)
    clock.advance(1)
    scaler.tick()
    assert "SPIN_UP_FAILED" in _kinds(scaler)
    assert scaler.state.lane_backoff["L4"]["consecutive_alloc_failures"] == 1
    assert scaler.state.lane_backoff["V5E1"]["consecutive_alloc_failures"] == 0


def test_async_metadata_isolated_per_session(tmp_path: Path) -> None:
    clock = Clock()
    scaler, driver = _async_scaler(
        tmp_path,
        clock,
        queues=["gpu-mid-p1", "tpu-p1"],
        qtf={"gpu-mid-p1": ["L4"], "tpu-p1": ["V5E1"]},
    )
    both_started = threading.Barrier(2)
    metadata = {
        "gpu-created": {
            "session_name": "gpu-created",
            "tier": "L4",
            "queues": ["gpu-mid-p1"],
            "worker_id": "cml-colab:gpu:L4:gpu-created",
        },
        "tpu-created": {
            "session_name": "tpu-created",
            "tier": "V5E1",
            "queues": ["tpu-p1"],
            "worker_id": "cml-colab:tpu:V5E1:tpu-created",
        },
    }

    def spin_up_worker(*, queue_name: str, **kwargs: object) -> str:
        both_started.wait(timeout=5)
        return "gpu-created" if queue_name == "gpu-mid-p1" else "tpu-created"

    driver.spin_up_worker.side_effect = spin_up_worker
    driver.session_metadata.side_effect = lambda name: dict(metadata[name])
    scaler.tick()
    _join_inflight(scaler)
    clock.advance(1)
    scaler.tick()
    assert _kinds(scaler).count("SPIN_UP") == 2
    for name, expected in metadata.items():
        assert scaler.state.sessions[name]["tier"] == expected["tier"]
        assert scaler.state.sessions[name]["queues"] == expected["queues"]
        assert scaler.state.sessions[name]["worker_id"] == expected["worker_id"]
        assert scaler.state.booting[name]["tier"] == expected["tier"]
        assert scaler.state.booting[name]["queues"] == expected["queues"]


def test_async_inflight_consumes_worker_slot(tmp_path: Path) -> None:
    clock = Clock()
    scaler, driver = _async_scaler(
        tmp_path,
        clock,
        queues=["gpu-mid-p1", "tpu-p1"],
        qtf={"gpu-mid-p1": ["L4"], "tpu-p1": ["V5E1"]},
        max_workers=1,
    )
    started = threading.Event()
    release = threading.Event()

    def spin_up_worker(*, queue_name: str, **kwargs: object) -> str:
        started.set()
        assert release.wait(timeout=5)
        return "gpu-created"

    driver.spin_up_worker.side_effect = spin_up_worker
    driver.session_metadata.return_value = {"session_name": "gpu-created", "tier": "L4"}
    scaler.tick()
    assert started.wait(timeout=5)
    assert driver.spin_up_worker.call_count == 1
    assert _kinds(scaler).count("SPIN_UP_STARTED") == 1
    release.set()
    _join_inflight(scaler)


def test_async_transient_and_exception_reaping(tmp_path: Path) -> None:
    clock = Clock()
    for exc, kind, transient, failures in (
        (ColabTransientError("temporary TLS"), "SPIN_UP_ABORTED", True, 0),
        (RuntimeError("unexpected"), "SPIN_UP_FAILED", False, 1),
    ):
        scaler, driver = _async_scaler(
            tmp_path / kind,
            clock,
            queues=["gpu-mid-p1"],
            qtf={"gpu-mid-p1": ["L4"]},
        )
        driver.spin_up_worker.side_effect = exc
        scaler.tick()
        _join_inflight(scaler)
        clock.advance(1)
        scaler.tick()
        assert kind in _kinds(scaler)
        lane = scaler.state.lane_backoff["L4"]
        assert lane["last_attempt_transient"] is transient
        assert lane["consecutive_alloc_failures"] == failures


def test_shutdown_does_not_wait_for_inflight_spin_up(tmp_path: Path) -> None:
    clock = Clock()
    scaler, driver = _async_scaler(
        tmp_path, clock, queues=["gpu-mid-p1"], qtf={"gpu-mid-p1": ["L4"]}
    )
    started = threading.Event()
    release = threading.Event()

    def spin_up_worker(**kwargs: object) -> str:
        started.set()
        assert release.wait(timeout=5)
        return "gpu-created"

    driver.spin_up_worker.side_effect = spin_up_worker
    scaler.tick()
    assert started.wait(timeout=5)
    scaler.monitor = MagicMock()
    scaler.shutdown()
    assert scaler.inflight_lanes() == {"L4"}
    driver.spin_down_worker.assert_not_called()
    scaler.keepalive.stop_all.assert_called_once()
    scaler.monitor.flush_logs.assert_called_once_with()
    scaler.monitor.detach_log_handler.assert_called_once_with()
    release.set()
    _join_inflight(scaler)


def test_cli_once_forces_synchronous_spin_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("pools:\n  - name: main\n    queues: [q0]\n    tiers: [L4]\n", encoding="utf-8")
    fake = MagicMock()
    captured: dict[str, object] = {}

    def build_scaler(config: ScalerConfig, **kwargs: object) -> MagicMock:
        captured.update(kwargs)
        return fake

    monkeypatch.setattr("clearml_colab_autoscaler.cli.build_scaler", build_scaler)
    assert main(["--config", str(path), "--once"]) == 0
    assert captured["async_spin_up"] is False
    fake.tick.assert_called_once_with()


def test_transient_tick_still_flushes_monitor_logs(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        enable_monitor=True,
        monitor_forward_logs=True,
    )
    scaler.monitor.detach_log_handler()
    scaler.monitor = MagicMock()
    cli.list_sessions.side_effect = ColabTransientError("temporary TLS")
    assert scaler.tick() == []
    scaler.monitor.flush_logs.assert_called_once_with()


def test_tick_reaps_late_tpu_orphan_and_releases_account_cap(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=[_queue("tpu-p1", [_entry(clock, "tpu-task", 40)])],
        max_workers=1,
        enable_monitor=False,
        max_account_tpu=1,
        spin_up_cooldown_seconds=30,
    )
    scaler.config.pools = legacy_pools(["tpu-p1"], {"tpu-p1": ["V5E1"]})
    active: list[ColabSession] = []
    cli.list_sessions.side_effect = lambda: list(active)
    cli.create_session.side_effect = ColabAllocationError("timed out")
    scaler.tick()
    assert len(scaler.driver._pending_orphan_watches) == 1

    orphan = ColabSession("?", "late-tpu", "V5E1", "standard", "TPU")
    active.append(orphan)

    def unassign(endpoint: str) -> None:
        active[:] = [session for session in active if session.endpoint_id != endpoint]

    cli.unassign_endpoint.side_effect = unassign
    clock.advance(1)
    scaler.tick()
    assert "ORPHAN_CLEANUP" in _kinds(scaler)
    cli.unassign_endpoint.assert_called_once_with("late-tpu")
    assert active == []
    assert "late-tpu" not in scaler.state.sessions
    assert scaler.driver._pending_orphan_watches == []

    cli.create_session.side_effect = None
    cli.create_session.return_value = NS(returncode=0)
    clock.advance(31)
    scaler.tick()
    assert "SPIN_UP" in _kinds(scaler)
    assert cli.create_session.call_count == 2


ACCOUNT_OPTIONS = [
    ColabAccountConfig(name="a", credentials_file="/etc/colab/a.json", max_gpu=1, max_tpu=1),
    ColabAccountConfig(name="b", credentials_file="/etc/colab/b.json", max_gpu=1, max_tpu=1),
]


def _multi_scaler(
    tmp_path: Path,
    clock: Clock,
    queues: list[str],
    qtf: dict[str, list[str]],
    **overrides: object,
) -> tuple[ColabPoolScaler, dict[str, MagicMock]]:
    entries = [_queue(name, [_entry(clock, f"task-{name}", 40)]) for name in queues]
    scaler, _cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=entries,
        enable_monitor=False,
        accounts=list(ACCOUNT_OPTIONS),
        **overrides,
    )
    scaler.config.pools = legacy_pools(queues, qtf)
    # make_scaler builds a single-account driver; rebuild it from the config so
    # the accounts become real slots, then swap in mocks per account.
    driver = ColabDriver.from_scaler_config(scaler.config, keepalive_manager=scaler.keepalive)
    clis: dict[str, MagicMock] = {}
    for name, slot in list(driver._accounts.items()):
        cli = MagicMock()
        cli.list_sessions.return_value = []
        cli.create_session.return_value = NS(returncode=0)
        cli.exec_file.return_value = NS(returncode=0)
        cli.unassign_endpoint.return_value = NS(returncode=0)
        clis[name] = cli
        driver._accounts[name] = dataclasses_replace(slot, cli=cli)
    scaler.driver = driver
    driver.set_scaler(scaler)
    # __init__ seeded bindings onto the original driver; replay them here.
    for source in (scaler.state.sessions, scaler.state.booting):
        for name, record in source.items():
            if record.get("account"):
                driver.register_session_account(name, record["account"])
    return scaler, clis


def test_multi_account_tick_fails_over_and_persists_routing(tmp_path: Path) -> None:
    clock = Clock()
    scaler, clis = _multi_scaler(
        tmp_path,
        clock,
        queues=["gpu-mid-p1", "tpu-p1"],
        qtf={"gpu-mid-p1": ["L4"], "tpu-p1": ["V5E1"]},
        max_workers=4,
        spin_up_cooldown_seconds=30,
    )
    # Account a already runs its single allowed L4 and refuses TPUs.
    existing = ColabSession("cml-colab-l4-a0", "ep-a0", "L4", "standard", "GPU", "a")
    clis["a"].list_sessions.return_value = [existing]
    # The long-running session is past boot grace, so it does not look like a
    # worker that is about to cover the queued demand.
    scaler.state.sessions[existing.name] = {
        "created_at": clock.t - 3600,
        "first_seen_at": clock.t - 3600,
        "idle_since": None,
        "draining": False,
        "ever_online": True,
        "offline_since": None,
        "tier": "L4",
        "worker_id": "",
        "queues": ["colab-p0"],
        "account": "a",
    }
    created: dict[str, list[ColabSession]] = {"a": [existing], "b": []}
    clis["a"].create_session.side_effect = ColabAllocationError("HTTP 412")
    clis["b"].list_sessions.side_effect = lambda: list(created["b"])

    def create_b(name: str, tier: str, high_mem: bool = False) -> NS:
        created["b"].append(
            ColabSession(
                name, f"ep-{name}", tier, "standard", "GPU" if tier == "L4" else "TPU", "b"
            )
        )
        return NS(returncode=0)

    clis["b"].create_session.side_effect = create_b

    # Tick 1 sees both accounts and gets the L4 from b: a is at its cap.
    actions = scaler.tick()
    assert _kinds(scaler) == ["SPIN_UP"]
    assert clis["b"].create_session.call_args.args[1] == "L4"
    l4 = next(a.session_name for a in actions if a.kind == "SPIN_UP")
    assert scaler.state.sessions[l4]["account"] == "b"
    assert scaler.state.sessions["cml-colab-l4-a0"]["account"] == "a"
    assert scaler.state.booting[l4]["account"] == "b"

    # Tick 2: a answers 412 for the TPU, b serves it in the same call.
    clock.advance(31)
    scaler.tick()
    tpu_actions = [a for a in scaler.last_actions if a.kind == "SPIN_UP"]
    assert len(tpu_actions) == 1 and tpu_actions[0].queue == "tpu-p1"
    tpu = tpu_actions[0].session_name
    assert scaler.state.sessions[tpu]["account"] == "b"
    assert [call.args[1] for call in clis["a"].create_session.call_args_list] == ["V5E1"]
    assert [call.args[1] for call in clis["b"].create_session.call_args_list] == ["L4", "V5E1"]
    assert scaler.driver.account_for_session(l4) == "b"
    assert scaler.driver.account_for_session("cml-colab-l4-a0") == "a"

    # Usage is summed across accounts and kept per account.
    clis["a"].get_usage.return_value = ColabUsage(1.0, 2.0, 1)
    clis["b"].get_usage.return_value = ColabUsage(40.0, 3.0, 2)
    usage = scaler._fetch_usage(clock.t)
    assert (usage.balance, usage.usage_rate, usage.active_assignments) == (41.0, 5.0, 3)
    assert scaler.state.account_usage["a"]["balance"] == 1.0
    assert scaler.state.account_usage["b"]["active_assignments"] == 2
    scaler.state.save()

    # Restart: the saved state restores session -> account routing.
    restarted, _ = _multi_scaler(
        tmp_path,
        clock,
        queues=["gpu-mid-p1", "tpu-p1"],
        qtf={"gpu-mid-p1": ["L4"], "tpu-p1": ["V5E1"]},
        spin_up_cooldown_seconds=30,
    )
    assert restarted.driver.account_for_session(l4) == "b"
    assert restarted.driver.account_for_session("cml-colab-l4-a0") == "a"
    restarted.driver.spin_down_worker(l4)
    assert restarted.driver._accounts["b"].cli.stop_session.called
    restarted.driver._accounts["a"].cli.stop_session.assert_not_called()


def test_multi_account_balance_guard_needs_only_one_paying_account(tmp_path: Path) -> None:
    clock = Clock()
    scaler, _clis = _multi_scaler(
        tmp_path,
        clock,
        queues=["gpu-mid-p1"],
        qtf={"gpu-mid-p1": ["L4", "A100"]},
        min_cu_balance=10.0,
        high_tier_min_cu_balance=50.0,
    )
    # Aggregate reading only: the pool-wide guard applies as before.
    scaler.state.last_usage = {"balance": 41.0, "usage_rate": 1.0, "fetched_at": clock.t}
    kept, guard = scaler._apply_balance_guard("gpu-mid-p1", ["L4", "A100"])
    assert guard is None and kept == ["L4"]

    scaler.state.account_usage = {
        "a": {"balance": 1.0, "usage_rate": 0.0, "active_assignments": 0, "fetched_at": clock.t},
        "b": {"balance": 60.0, "usage_rate": 0.0, "active_assignments": 0, "fetched_at": clock.t},
    }
    kept, guard = scaler._apply_balance_guard("gpu-mid-p1", ["L4", "A100"])
    assert guard is None and kept == ["L4", "A100"]

    # A single poor account is skipped by the driver, not by the pool guard.
    resource = scaler._spin_up_resource(["L4"])
    assert resource["account_balances"] == {"a": 1.0, "b": 60.0}
    assert resource["min_cu_balance"] == 10.0
    assert resource["account_selection_policy"] == "highest_balance"

    # Nobody can pay: block everything.
    scaler.state.account_usage["b"]["balance"] = 2.0
    kept, guard = scaler._apply_balance_guard("gpu-mid-p1", ["L4", "A100"])
    assert kept == [] and guard is not None and guard.kind == "SKIP_LOW_BALANCE"


def test_single_account_driver_ignores_account_fields(tmp_path: Path) -> None:
    clock = Clock()
    scaler, _cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=[_queue("colab-p0")],
        enable_monitor=False,
    )
    assert scaler.driver.is_multi_account is False
    assert scaler.driver.account_names() == ["default"]
    assert scaler.state.account_usage == {}
    assert scaler._account_balances() == {}
    assert scaler._spin_up_resource(["L4"])["account_balances"] == {}


def test_multi_account_balance_guard_zero_floor_and_stale_account_ignored(tmp_path: Path) -> None:
    clock = Clock()
    scaler, _clis = _multi_scaler(
        tmp_path,
        clock,
        queues=["gpu-high-p1"],
        qtf={"gpu-high-p1": ["G4", "L4"]},
        min_cu_balance=0.0,
        high_tier_min_cu_balance=0.0,
    )
    scaler.state.last_usage = {"balance": -1.0, "usage_rate": 0.0, "fetched_at": clock.t}
    scaler.state.account_usage = {
        "a": {"balance": -1.0, "usage_rate": 0.0, "active_assignments": 0, "fetched_at": clock.t},
        "b": {"balance": -1.0, "usage_rate": 0.0, "active_assignments": 0, "fetched_at": clock.t},
        "removed": {
            "balance": 999.0,
            "usage_rate": 0.0,
            "active_assignments": 0,
            "fetched_at": clock.t,
        },
    }
    kept, guard = scaler._apply_balance_guard("gpu-high-p1", ["G4", "L4"])
    assert guard is None and kept == ["G4", "L4"]
    assert set(scaler._known_account_balances()) == {"a", "b"}


def _stranded_task(task_id: str, worker_id: str, clock: Clock, *, artifacts: int = 1) -> NS:
    return NS(
        id=task_id,
        name="train",
        status="in_progress",
        last_worker=worker_id,
        last_iteration=7,
        execution=NS(
            queue="colab-p2",
            artifacts=[NS(key=f"ckpt-{index}") for index in range(artifacts)],
        ),
        script=NS(requirements=NS(org_pip="torch==2.0", pip="")),
        started=_aware(clock, 30),
    )


def _stopped(scaler: ColabPoolScaler, clock: Clock, session: str, worker_id: str) -> None:
    scaler.state.recently_stopped_workers[worker_id] = {
        "session_name": session,
        "stopped_at": clock.t,
        "queues": ["colab-p2"],
    }


def test_recovery_waits_for_dying_worker_to_leave_clearml(tmp_path: Path) -> None:
    clock = Clock()
    session = "cml-colab-l4-dying1"
    worker_id = f"cml-colab:gpu:L4:{session}"
    dying = _worker(clock, worker_id=worker_id, queues=[NS(name="colab-p2")])

    def build(path: Path, workers: list[NS]) -> tuple[ColabPoolScaler, MagicMock]:
        scaler, _cli, api = make_scaler(
            path, clock, sessions=[], workers=workers, enable_monitor=False
        )
        api.tasks.get_all.side_effect = lambda **kwargs: NS(
            tasks=[_stranded_task("task-1", worker_id, clock)]
        )
        api.tasks.clone.return_value = NS(id="clone-1")
        _stopped(scaler, clock, session, worker_id)
        return scaler, api

    # The VM is gone from `colab sessions` but ClearML still lists its agent:
    # re-enqueueing now would let that agent grab the clone before it dies.
    scaler, api = build(tmp_path, [dying])
    scaler.tick()
    assert "ORPHAN_RECOVERY_DEFERRED" in _kinds(scaler)
    assert "RECOVER_ORPHAN_TASK" not in _kinds(scaler)
    api.tasks.stop.assert_not_called()
    api.tasks.clone.assert_not_called()
    api.tasks.enqueue.assert_not_called()

    # Once the agent disappears from ClearML the task is recovered at once.
    api.workers.get_all.return_value = []
    clock.advance(1)
    scaler.tick()
    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)
    api.tasks.enqueue.assert_called_once_with(task="clone-1", queue_name="colab-p2")

    # An agent that lingers past the defer limit must not stall recovery.
    scaler, api = build(tmp_path / "linger", [dying])
    scaler.tick()
    assert "ORPHAN_RECOVERY_DEFERRED" in _kinds(scaler)
    clock.advance(59)
    scaler.tick()
    api.tasks.clone.assert_not_called()
    clock.advance(2)
    scaler.tick()
    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)
    assert api.tasks.clone.call_count == 1


def test_clone_grabbed_by_dying_worker_is_recovered_as_second_attempt(
    tmp_path: Path,
) -> None:
    clock = Clock()
    session = "cml-colab-l4-dying2"
    worker_id = f"cml-colab:gpu:L4:{session}"
    scaler, _cli, api = make_scaler(tmp_path, clock, sessions=[], workers=[], enable_monitor=False)
    # The parent (attempt 1) was recovered once and produced the clone as
    # attempt 2; the dying agent then dequeued that clone. Only the stopped
    # parent is blocked from recovery, so the child is still recovered.
    scaler.state.recovered_orphans["parent"] = {
        "new_task_id": "child",
        "recovered_at": clock.t - 2,
        "root_task_id": "parent",
        "attempt": 2,
    }
    api.tasks.get_all.side_effect = lambda **kwargs: NS(
        tasks=[_stranded_task("child", worker_id, clock, artifacts=0)]
    )
    api.tasks.clone.return_value = NS(id="clone-2")
    _stopped(scaler, clock, session, worker_id)
    scaler.tick()

    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)
    api.tasks.clone.assert_called_once_with(task="child", new_task_parent="child")
    assert scaler.state.recovered_orphans["child"] == {
        "new_task_id": "clone-2",
        "recovered_at": clock.t,
        "root_task_id": "parent",
        "attempt": 3,
    }
    assert scaler.state.recovered_orphans["parent"]["attempt"] == 2


def test_recovery_lineage_cap_stops_the_loop(tmp_path: Path) -> None:
    clock = Clock()
    session = "cml-colab-l4-cap1"
    worker_id = f"cml-colab:gpu:L4:{session}"
    scaler, _cli, api = make_scaler(tmp_path, clock, sessions=[], workers=[], enable_monitor=False)
    scaler.state.recovered_orphans["child-2"] = {
        "new_task_id": "child-3",
        "recovered_at": clock.t - 3,
        "root_task_id": "root",
        "attempt": 3,
    }
    api.tasks.get_all.side_effect = lambda **kwargs: NS(
        tasks=[_stranded_task("child-3", worker_id, clock)]
    )
    _stopped(scaler, clock, session, worker_id)
    scaler.tick()

    assert "ORPHAN_RECOVERY_CAP_REACHED" in _kinds(scaler)
    assert "RECOVER_ORPHAN_TASK" not in _kinds(scaler)
    api.tasks.clone.assert_not_called()
    api.tasks.enqueue.assert_not_called()
    assert scaler.state.recovered_orphans["child-3"]["capped"] is True
    # The cap is reported once; later ticks leave the task alone.
    clock.advance(1)
    assert scaler.tick() == []


def test_ghost_worker_task_recovered_after_grace(tmp_path: Path) -> None:
    clock = Clock()
    ghost_session = "cml-colab-l4-ghost1"
    ghost_worker = f"cml-colab:gpu:L4:{ghost_session}"
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[],
        workers=[],
        queues=[_queue("colab-p2")],
        enable_monitor=False,
    )
    assert scaler.state.recently_stopped_workers == {}
    api.tasks.get_all.side_effect = lambda **kwargs: NS(
        tasks=[_stranded_task("ghost-task", ghost_worker, clock)]
    )
    api.tasks.clone.return_value = NS(id="clone-ghost")

    scaler.tick()
    assert scaler.state.ghost_tasks == {"ghost-task": clock.t}
    api.tasks.clone.assert_not_called()

    clock.advance(31)
    scaler.tick()
    assert scaler.state.ghost_tasks == {"ghost-task": clock.t - 31}
    api.tasks.clone.assert_not_called()

    clock.advance(89)  # 120s since first seen: past the grace
    scaler.tick()
    assert "RECOVER_ORPHAN_TASK" in _kinds(scaler)
    api.tasks.clone.assert_called_once_with(task="ghost-task", new_task_parent="ghost-task")
    api.tasks.enqueue.assert_called_once_with(task="clone-ghost", queue_name="colab-p2")
    assert scaler.state.ghost_tasks == {}
    # A lineage root is attempt 1; the clone it produced is attempt 2.
    assert scaler.state.recovered_orphans["ghost-task"]["attempt"] == 2
    # A task that stops being a ghost is forgotten on the next scan.
    api.tasks.get_all.side_effect = lambda **kwargs: NS(tasks=[])
    clock.advance(31)
    scaler.state.ghost_tasks["other"] = clock.t
    scaler.tick()
    assert scaler.state.ghost_tasks == {}


def test_ghost_sweep_never_touches_external_or_live_workers(tmp_path: Path) -> None:
    clock = Clock()
    live_session = "cml-colab-l4-live1"
    live_worker = f"cml-colab:gpu:L4:{live_session}"
    busy = _worker(clock, worker_id=live_worker, task=NS(id="live-task"))
    scaler, _cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(live_session, "L4")],
        workers=[busy],
        enable_monitor=False,
    )
    api.tasks.get_all.side_effect = lambda **kwargs: NS(
        tasks=[
            _stranded_task("ext-task", "external-gpu-1:gpu0", clock),
            _stranded_task("live-task", live_worker, clock),
        ]
    )
    for step in (0, 121, 400):
        clock.advance(step or 1)
        scaler.tick()
    assert "RECOVER_ORPHAN_TASK" not in _kinds(scaler)
    assert scaler.state.ghost_tasks == {}
    api.tasks.stop.assert_not_called()
    api.tasks.clone.assert_not_called()
    api.tasks.enqueue.assert_not_called()


def test_ghost_worker_sweep_can_be_disabled(tmp_path: Path) -> None:
    clock = Clock()
    ghost_worker = "cml-colab:gpu:L4:cml-colab-l4-ghost2"
    scaler, _cli, api = make_scaler(
        tmp_path, clock, sessions=[], workers=[], enable_monitor=False, ghost_worker_grace_seconds=0
    )
    api.tasks.get_all.side_effect = lambda **kwargs: NS(
        tasks=[_stranded_task("ghost-task", ghost_worker, clock)]
    )
    clock.advance(500)
    scaler.tick()
    api.tasks.get_all.assert_not_called()
    assert "RECOVER_ORPHAN_TASK" not in _kinds(scaler)


# --- Multi-account usage: a partial fetch must not collapse the pool total ---


def _usage_pool(tmp_path: Path, clock: Clock) -> tuple[ColabPoolScaler, dict[str, MagicMock]]:
    scaler, clis = _multi_scaler(
        tmp_path,
        clock,
        queues=["gpu-mid-p1"],
        qtf={"gpu-mid-p1": ["L4"]},
    )
    clis["a"].get_usage.return_value = ColabUsage(0.0, 0.0, 0)
    clis["b"].get_usage.return_value = ColabUsage(950.26, 4.0, 1)
    return scaler, clis


def _recording_urlopen(sent: list[dict[str, object]]) -> Any:
    def send(request: Any, timeout: float = 0) -> Any:
        sent.append({"body": request.data})
        return NS(status=200)

    return send


def _detach(b: MagicMock) -> None:
    b.get_usage.side_effect = ConnectionResetError("connection was lost")


def test_partial_usage_fetch_carries_a_fresh_cache_for_the_failed_account(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clock = Clock()
    scaler, clis = _usage_pool(tmp_path, clock)

    first = scaler._fetch_usage(clock.t)
    assert first is not None and first.balance == 950.26

    # Tick 2: b's `colab usage` drops on the network; a still reports 0.00.
    clock.advance(300)
    _detach(clis["b"])
    with caplog.at_level(logging.WARNING, logger="clearml_colab_autoscaler.scaler"):
        usage = scaler._fetch_usage(clock.t)
    assert usage is not None
    assert usage.balance == 950.26  # not the 0.0 of the one account that answered
    assert (usage.usage_rate, usage.active_assignments) == (4.0, 1)
    assert scaler.state.last_usage["balance"] == 950.26
    assert scaler.state.account_usage["b"]["fetched_at"] == clock.t - 300  # cache untouched
    assert set(scaler._last_account_usages) == {"a", "b"}
    assert "using cached usage for account b" in caplog.text


def test_partial_usage_fetch_does_not_trip_the_cost_fuse_or_alert(
    tmp_path: Path,
) -> None:
    clock = Clock()
    scaler, clis = _usage_pool(tmp_path, clock)
    scaler.config.enable_monitor = True
    scaler.config.min_cu_balance = 100.0
    scaler.config.tier_min_cu_balance = {"G4": 500.0, "A100": 500.0, "H100": 500.0}
    scaler.monitor.report = MagicMock()
    sent: list[dict[str, object]] = []
    alerter = WebhookAlerter(
        "https://hooks.example.com/services/T000/B000/XXXX",
        "generic",
        cooldown_seconds=0.0,
        urlopen=_recording_urlopen(sent),
    )
    scaler.attach_webhooks(alerter)

    # A queued L4 task on a healthy pool: the first tick allocates nothing new
    # without capacity, but the usage path and the fuses all run.
    scaler.tick()
    assert scaler.state.last_usage["balance"] == 950.26

    clock.advance(300)
    _detach(clis["b"])
    scaler.tick()

    # The fuse sees the real total, not 0.0: nothing is refused for balance.
    assert [a.kind for a in scaler.last_actions if "BALANCE" in a.kind] == []
    assert scaler.state.last_usage["balance"] == 950.26
    kept, blocked = scaler._apply_balance_guard("gpu-mid-p1", ["L4", "G4"])
    assert kept == ["L4", "G4"] and blocked is None
    # The monitor got the carried total and both per-account series.
    report = scaler.monitor.report.call_args.kwargs
    assert report["usage"].balance == 950.26
    assert set(report["account_usages"]) == {"a", "b"}
    # And no false BALANCE_LOW reached the webhook.
    events = [json.loads(str(call["body"]))["event"] for call in sent]
    assert "BALANCE_LOW" not in events


def test_cold_start_partial_usage_fetch_keeps_the_last_total_and_returns_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clock = Clock()
    scaler, clis = _usage_pool(tmp_path, clock)
    # No cache for b yet, and a previous total from before a restart.
    scaler.state.last_usage = {"balance": 950.26, "usage_rate": 4.0, "active_assignments": 1}

    _detach(clis["b"])
    with caplog.at_level(logging.WARNING, logger="clearml_colab_autoscaler.scaler"):
        assert scaler._fetch_usage(clock.t) is None
    assert scaler.state.last_usage["balance"] == 950.26  # not overwritten with 0.0
    assert "b" not in scaler.state.account_usage
    # The healthy account still updates its own series.
    assert scaler._last_account_usages == {"a": ColabUsage(0.0, 0.0, 0)}
    assert "skipping combined usage total: missing usage for account(s) b" in caplog.text


def test_stale_cached_usage_counts_as_missing(tmp_path: Path) -> None:
    clock = Clock()
    scaler, clis = _usage_pool(tmp_path, clock)
    assert scaler._fetch_usage(clock.t) is not None
    ttl = scaler._usage_cache_ttl()
    assert ttl == max(3.0 * scaler.config.monitor_interval_seconds, 1800.0)

    _detach(clis["b"])
    # One second past the TTL the cache can no longer stand in.
    clock.t = scaler.state.account_usage["b"]["fetched_at"] + ttl + 1.0
    assert scaler._fetch_usage(clock.t) is None
    assert scaler.state.last_usage["fetched_at"] != clock.t
    assert "b" not in scaler._last_account_usages

    # Inside the TTL it can.
    clock.t = scaler.state.account_usage["b"]["fetched_at"] + ttl
    recovered = scaler._fetch_usage(clock.t)
    assert recovered is not None and recovered.balance == 950.26


def test_usage_without_account_names_falls_back_to_the_state_cache(tmp_path: Path) -> None:
    clock = Clock()
    scaler, clis = _usage_pool(tmp_path, clock)
    assert scaler._fetch_usage(clock.t) is not None
    # A driver double that exposes neither account_names nor enabled slots.
    del clis["b"].get_usage.side_effect
    _detach(clis["b"])
    driver = NS(
        is_multi_account=True,
        get_all_usage=lambda: {"a": ColabUsage(0.0, 0.0, 0)},
    )
    scaler.driver = driver
    clock.advance(60)
    usage = scaler._fetch_usage(clock.t)
    assert usage is not None and usage.balance == 950.26


def test_partial_usage_fetch_keeps_the_prometheus_total(
    tmp_path: Path,
) -> None:
    clock = Clock()
    scaler, clis = _usage_pool(tmp_path, clock)
    scaler._fetch_usage(clock.t)
    _detach(clis["b"])
    clock.advance(60)
    assert scaler._fetch_usage(clock.t) is not None

    store = MetricsStore(clock=lambda: clock.t)
    store.record(
        snapshot_from_pool(
            state=scaler.state,
            sessions=[],
            managed=[],
            external=[],
            queues={},
            accounts_total=2,
        )
    )
    text = store.render()
    assert "clearml_colab_balance_total_cu 950.26" in text
    assert 'clearml_colab_balance_cu{account="a"} 0.0' in text
    assert 'clearml_colab_balance_cu{account="b"} 950.26' in text


def test_cold_start_tick_alerts_nothing_on_a_partial_first_reading(
    tmp_path: Path,
) -> None:
    """Tick 1 of a new two-account pool: a answers 0.0 CU, b fails outright."""
    clock = Clock()
    scaler, clis = _usage_pool(tmp_path, clock)
    scaler.config.enable_monitor = True
    scaler.config.min_cu_balance = 100.0
    scaler.monitor.report = MagicMock()
    sent: list[dict[str, object]] = []
    scaler.attach_webhooks(
        WebhookAlerter(
            "https://hooks.example.com/services/T000/B000/XXXX",
            "generic",
            cooldown_seconds=0.0,
            urlopen=_recording_urlopen(sent),
        )
    )
    _detach(clis["b"])

    scaler.tick()
    assert scaler.state.last_usage is None  # no total was invented
    assert set(scaler.state.account_usage) == {"a"}
    events = [json.loads(str(call["body"]))["event"] for call in sent]
    assert "BALANCE_LOW" not in events
