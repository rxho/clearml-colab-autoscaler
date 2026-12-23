from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from clearml_colab_autoscaler.colab_cli import ColabSession, ColabTransientError, CommandResult
from clearml_colab_autoscaler.config import ConfigError, load_config
from clearml_colab_autoscaler.keepalive import (
    KeepaliveManager,
    render_heartbeat_script,
    validate_keepalive_timeouts,
)

ROOT = Path(__file__).resolve().parents[1]
MANAGED = ColabSession("cml-colab-l4-abc123", "ep", "L4", "standard", "GPU")


def _manager(cli: MagicMock, **overrides: object) -> KeepaliveManager:
    values: dict[str, object] = {
        "tick_sec": 20.0,
        "rotate_sec": 90.0,
        "exec_timeout": 140.0,
        "os_timeout": 175.0,
        "max_consecutive_misses": 2,
        "failure_backoff": 0.0,
        "join_timeout": 2.0,
    }
    values.update(overrides)
    return KeepaliveManager(cli, session_prefix="cml-colab-", **values)  # type: ignore[arg-type]


def _join(manager: KeepaliveManager, name: str) -> None:
    thread = manager._threads.get(name)
    if thread is not None:
        thread.join(2)
        assert not thread.is_alive()


def test_timeout_invariant_rejects_deadlock_windows() -> None:
    with pytest.raises(ValueError, match="os_timeout"):
        validate_keepalive_timeouts(
            os_timeout=175,
            exec_timeout=100,
            rotate_sec=90,
            tick_sec=20,
        )
    with pytest.raises(ValueError, match="os_timeout"):
        KeepaliveManager(MagicMock(), exec_timeout=140, os_timeout=140, rotate_sec=90, tick_sec=20)
    validate_keepalive_timeouts(os_timeout=175, exec_timeout=140, rotate_sec=90, tick_sec=20)


def test_example_config_satisfies_timeout_invariant() -> None:
    config = load_config(ROOT / "config.example.yaml", environ={})
    assert config.keepalive_os_timeout_seconds > config.keepalive_exec_timeout_seconds
    assert config.keepalive_exec_timeout_seconds > (
        config.keepalive_rotate_seconds + config.keepalive_tick_seconds
    )


def test_config_rejects_broken_keepalive_invariant(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "keepalive:\n  tick_seconds: 20\n  rotate_seconds: 90\n"
        "  exec_timeout_seconds: 100\n  os_timeout_seconds: 175\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="keepalive timeout invariant"):
        load_config(path, environ={})


def test_heartbeat_script_ticks_and_uses_bounded_timeouts() -> None:
    script = render_heartbeat_script(90, 20)
    compile(script, "heartbeat.py", "exec")
    assert "flush=True" in script
    assert "PID alive" in script
    assert "PID dead" in script
    assert "time.sleep" in script

    cli = MagicMock()
    captured: dict[str, object] = {}

    def exec_file(session: str, path: str, **kwargs: object) -> CommandResult:
        captured["script"] = Path(path).read_text(encoding="utf-8")
        captured["exec_timeout"] = kwargs["exec_timeout"]
        captured["os_timeout"] = kwargs["os_timeout"]
        return CommandResult(0, "PID alive\n", "")

    cli.exec_file.side_effect = exec_file
    cli.list_sessions.return_value = [MANAGED]
    manager = _manager(cli)
    manager.start(MANAGED.name, max_iterations=1)
    _join(manager, MANAGED.name)
    assert "flush=True" in str(captured["script"])
    assert captured["exec_timeout"] == 140
    assert captured["os_timeout"] == 175


def test_startup_reconcile_attaches_only_managed_sessions() -> None:
    cli = MagicMock()
    other = ColabSession("manual-l4", "ep2", "L4", "standard", "GPU")
    cli.list_sessions.return_value = [MANAGED, other]
    cli.exec_file.return_value = CommandResult(0, "PID alive\n", "")
    manager = _manager(cli)
    try:
        attached = manager.reconcile()
        assert attached == [MANAGED.name]
        assert manager.is_running(MANAGED.name)
        assert not manager.is_running(other.name)
    finally:
        manager.stop_all()


def test_transient_listing_does_not_stop_the_loop() -> None:
    cli = MagicMock()
    cli.exec_file.return_value = CommandResult(0, "PID alive\n", "")
    cli.list_sessions.side_effect = [
        ColabTransientError("SSLEOFError"),
        ColabTransientError("network timeout"),
        [MANAGED],
    ]
    manager = _manager(cli)
    manager.start(MANAGED.name, max_iterations=3)
    _join(manager, MANAGED.name)
    assert cli.exec_file.call_count == 3
    assert manager.miss_count(MANAGED.name) == 0
    assert MANAGED.name not in manager._gone


def test_genuine_miss_stops_after_consecutive_successful_listings() -> None:
    cli = MagicMock()
    cli.exec_file.return_value = CommandResult(0, "PID dead\n", "")
    cli.list_sessions.return_value = []
    manager = _manager(cli)
    manager.start(MANAGED.name, max_iterations=5)
    _join(manager, MANAGED.name)
    assert manager.miss_count(MANAGED.name) == 2
    assert not manager.is_running(MANAGED.name)
    assert MANAGED.name in manager._gone


def test_keepalive_refuses_unmanaged_session() -> None:
    manager = _manager(MagicMock())
    with pytest.raises(ValueError, match="manual-l4"):
        manager.start("manual-l4")


def test_cli_resolver_routes_each_session_to_its_account() -> None:
    fallback = MagicMock()
    first = MagicMock()
    second = MagicMock()
    other = "cml-colab-t4-def456"
    clis = {MANAGED.name: first, other: second}
    listed = [MANAGED, ColabSession(other, "ep2", "T4", "standard", "GPU")]

    # A gate keeps each heartbeat blocked until the manager has been told to
    # stop, so the loop can never tick twice before stop_all() runs.
    entered = {name: threading.Event() for name in clis}
    release = threading.Event()

    def exec_file(session: str, path: str, **kwargs: object) -> CommandResult:
        entered[session].set()
        assert release.wait(5), "test never released the heartbeat"
        return CommandResult(0, "ok", "")

    first.exec_file.side_effect = exec_file
    second.exec_file.side_effect = exec_file
    manager = _manager(
        fallback,
        cli_resolver=lambda name: clis[name],
        sessions_provider=lambda: list(listed),
        failure_backoff=0.0,
        join_timeout=0.05,
    )
    # reconcile() lists through the provider, never through the fallback CLI.
    assert sorted(manager.reconcile()) == [MANAGED.name, other]
    for name in clis:
        assert entered[name].wait(5)
        assert manager._cli_for(name) is clis[name]
    threads = [manager._threads[name] for name in clis]

    manager.stop_all()
    release.set()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()

    # Exactly one heartbeat each, delivered to the session's own account CLI.
    assert first.exec_file.call_count == 1
    assert second.exec_file.call_count == 1
    assert first.exec_file.call_args.args[0] == MANAGED.name
    assert second.exec_file.call_args.args[0] == other
    first.cancel.assert_called_once_with(f"exec:{MANAGED.name}")
    second.cancel.assert_called_once_with(f"exec:{other}")
    fallback.exec_file.assert_not_called()
    fallback.list_sessions.assert_not_called()

    # A loop iteration that is allowed to finish also lists sessions through
    # the owning CLI before it exits.
    gate = threading.Event()
    second.exec_file.side_effect = None
    second.exec_file.return_value = CommandResult(0, "ok", "")
    second.list_sessions.return_value = listed

    def once(session: str, path: str, **kwargs: object) -> CommandResult:
        gate.set()
        return CommandResult(0, "ok", "")

    first.exec_file.side_effect = once
    single = _manager(fallback, cli_resolver=lambda name: clis[name], failure_backoff=0.0)
    single.start(MANAGED.name, max_iterations=1)
    assert gate.wait(5)
    _join(single, MANAGED.name)
    assert first.list_sessions.call_count == 1
    fallback.list_sessions.assert_not_called()
