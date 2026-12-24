from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from clearml_colab_autoscaler import __version__, cli
from clearml_colab_autoscaler.colab_cli import ColabSession, ColabTransientError
from clearml_colab_autoscaler.common import ScalerAction
from clearml_colab_autoscaler.config import ConfigError, ScalerConfig, load_config
from clearml_colab_autoscaler.observability import (
    CONTENT_TYPE,
    MetricsStore,
    ObservabilityServer,
    TickSnapshot,
    escape_label,
    format_value,
    snapshot_from_pool,
)
from test_config import _make_config, write_yaml
from test_scaler import NS, Clock, _queue, _session, make_scaler

ROOT = Path(__file__).resolve().parents[1]
HEALTHCHECK = ROOT / "scripts" / "healthcheck.py"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _get(url: str) -> tuple[int, str, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.headers["Content-Type"], response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers["Content-Type"], exc.read().decode()


# -- rendering helpers ---------------------------------------------------


def test_label_and_number_rendering() -> None:
    assert escape_label('a"b\\c\nd') == 'a\\"b\\\\c\\nd'
    assert format_value(3) == "3" and format_value(True) == "1"
    assert format_value(87.53) == "87.53" and format_value(None) == "NaN"


# -- store ---------------------------------------------------------------


def test_health_during_startup_then_follows_the_tick() -> None:
    now = [1000.0]
    store = MetricsStore(clock=lambda: now[0])
    code, body = store.health(120.0)
    assert code == 200 and body["status"] == "ok"  # startup grace
    assert body["version"] == __version__ and body["last_tick_age_seconds"] is None

    now[0] += 121.0
    assert store.health(120.0)[0] == 503  # no tick ever arrived

    store.record(TickSnapshot(clearml_ok=True, colab_ok=True, accounts_total=2), now=now[0])
    code, body = store.health(120.0)
    assert code == 200 and body == {
        "status": "ok",
        "version": __version__,
        "last_tick_age_seconds": 0.0,
        "clearml_ok": True,
        "colab_ok": True,
        "accounts_total": 2,
        "accounts_healthy": 0,
    }
    now[0] += 120.0
    assert store.health(120.0)[0] == 200
    now[0] += 0.5
    assert store.health(120.0)[0] == 503  # stale


def test_aborted_tick_updates_flags_but_keeps_numbers_and_timestamp() -> None:
    now = [1000.0]
    store = MetricsStore(clock=lambda: now[0])
    store.record(TickSnapshot(clearml_ok=True, accounts_total=1, balance={"a": 5.0}), now=now[0])
    now[0] += 10.0
    store.record(colab_ok=False)  # `colab sessions` failed: the tick was skipped
    code, body = store.health(120.0)
    assert code == 200 and body["colab_ok"] is False and body["last_tick_age_seconds"] == 10.0
    assert 'clearml_colab_balance_cu{account="a"} 5.0' in store.render()

    store.record(clearml_ok=False)  # ClearML itself failed
    assert store.health(120.0)[0] == 503


def test_counters_are_cumulative_and_monotonic() -> None:
    store = MetricsStore()
    store.record(spin_ups=[("default", "L4", "success")])
    store.record(spin_ups=[("default", "L4", "success"), ("default", "L4", "failed")])
    store.record(recoveries=["clone", "clone", "capped"])
    text = store.render()
    assert 'clearml_colab_spin_up_total{account="default",tier="L4",result="success"} 2' in text
    assert 'clearml_colab_spin_up_total{account="default",tier="L4",result="failed"} 1' in text
    assert 'clearml_colab_orphan_recoveries_total{mode="clone"} 2' in text
    assert 'clearml_colab_orphan_recoveries_total{mode="capped"} 1' in text
    assert "# TYPE clearml_colab_spin_up_total counter" in text


def test_metrics_text_covers_every_family() -> None:
    snapshot = TickSnapshot(
        last_tick_at=1700000000.0,
        last_tick_duration_seconds=0.25,
        clearml_ok=True,
        accounts_total=2,
        balance={"a": 1.5, "b": 10.0},
        usage_rate={"a": 0.5, "b": 2.0},
        idle_burn_cu_hr=3.43,
        sessions=[{"account": "a", "tier": "L4", "managed": "true"}],
        workers=[{"kind": "managed", "state": "busy"}, {"kind": "external", "state": "idle"}],
        queue_backlog={"q0": 3, 'q"1': 0},
        gpu_metrics=[
            {"worker": "w1", "tier": "L4", "gpu_utilization": 55.0, "power_tdp_pct": None}
        ],
    )
    store = MetricsStore()
    store.record(snapshot, now=1700000000.0)  # record() stamps the tick time
    text = store.render()
    for name in (
        "clearml_colab_balance_cu",
        "clearml_colab_balance_total_cu",
        "clearml_colab_usage_rate_cu_hr",
        "clearml_colab_usage_rate_total_cu_hr",
        "clearml_colab_idle_burn_cu_hr",
        "clearml_colab_active_sessions",
        "clearml_colab_workers",
        "clearml_colab_queue_backlog",
        "clearml_colab_spin_up_total",
        "clearml_colab_orphan_recoveries_total",
        "clearml_colab_worker_gpu_utilization_pct",
        "clearml_colab_worker_gpu_power_tdp_pct",
        "clearml_colab_tick_duration_seconds",
        "clearml_colab_last_tick_timestamp_seconds",
    ):
        assert f"# HELP {name} " in text and f"# TYPE {name} " in text
    assert text.count("# TYPE clearml_colab_spin_up_total counter") == 1
    assert 'clearml_colab_active_sessions{account="a",tier="L4",managed="true"} 1' in text
    assert 'clearml_colab_workers{kind="managed",state="busy"} 1' in text
    assert 'clearml_colab_queue_backlog{queue="q\\"1"} 0' in text
    assert 'clearml_colab_worker_gpu_utilization_pct{worker="w1",tier="L4"} 55.0' in text
    assert "clearml_colab_worker_gpu_power_tdp_pct{" not in text  # no reading
    assert "clearml_colab_balance_total_cu 11.5" in text
    assert "clearml_colab_usage_rate_total_cu_hr 2.5" in text
    assert "clearml_colab_idle_burn_cu_hr 3.43" in text
    assert "clearml_colab_tick_duration_seconds 0.25" in text
    assert "clearml_colab_last_tick_timestamp_seconds 1700000000.0" in text
    assert text.endswith("\n")
    # A family with no reading still has its headers and no sample line.
    empty = MetricsStore().render()
    assert "# TYPE clearml_colab_idle_burn_cu_hr gauge\n" in empty
    assert not any(line.startswith("clearml_colab_idle_burn_cu_hr ") for line in empty.splitlines())


def test_snapshot_from_pool_reads_what_the_tick_already_fetched() -> None:
    state = SimpleNamespace(
        sessions={"cml-colab-l4-a1": {}},
        account_usage={"second": {"balance": 2.0, "usage_rate": 1.0}},
        last_usage={"balance": 9.0, "usage_rate": 4.0, "active_assignments": 1},
        telemetry={
            "idle_burn_cu_hr": 1.25,
            "workers": {
                "cml-colab-l4-a1": {
                    "name": "cml-colab-l4-a1",
                    "tier": "l4",
                    "gpu_utilization": 10.0,
                    "power_tdp_pct": 20.0,
                }
            },
        },
    )
    sessions = [
        ColabSession("cml-colab-l4-a1", "ep1", "L4", "standard", "GPU", "second"),
        ColabSession("manual-l4", "ep2", "l4", "standard", "GPU", "second"),
        ColabSession("?", "ep3", "V5E1", "standard", "TPU", "second"),
    ]
    busy = NS(id="cml-colab:gpu:L4:cml-colab-l4-a1", task=NS(id="t1"))
    idle_external = NS(id="external:gpu0", task=None)
    snapshot = snapshot_from_pool(
        state=state,
        sessions=sessions,
        managed=[busy],
        external=[idle_external],
        queues={"q0": NS(entries=[1, 2])},
        accounts_total=2,
        session_prefix="cml-colab-",
    )
    assert snapshot.balance == {"second": 2.0} and snapshot.accounts_total == 2
    assert snapshot.idle_burn_cu_hr == 1.25
    assert snapshot.sessions == [
        {"account": "second", "tier": "L4", "managed": "true"},
        {"account": "second", "tier": "L4", "managed": "false"},
        {"account": "second", "tier": "V5E1", "managed": "false"},
    ]
    assert snapshot.workers == [
        {"kind": "managed", "state": "busy"},
        {"kind": "external", "state": "idle"},
    ]
    assert snapshot.queue_backlog == {"q0": 2}
    assert snapshot.gpu_metrics[0]["power_tdp_pct"] == 20.0

    # Single-account pools report the pool-wide reading under "default".
    single = SimpleNamespace(sessions={}, account_usage={}, last_usage=state.last_usage)
    assert snapshot_from_pool(
        state=single, sessions=[], managed=[], external=[], queues={}, accounts_total=1
    ).balance == {"default": 9.0}


# -- HTTP server ---------------------------------------------------------


def test_http_server_serves_health_metrics_and_404() -> None:
    store = MetricsStore()
    store.record(TickSnapshot(clearml_ok=True, balance={"a": 1.0}, accounts_total=1))
    server = ObservabilityServer("127.0.0.1", 0, store, stale_seconds=60.0)
    server.start()
    server.start()  # idempotent
    base = f"http://127.0.0.1:{server.port}"
    try:
        code, content_type, body = _get(f"{base}/healthz")
        assert code == 200 and content_type == "application/json"
        assert json.loads(body)["status"] == "ok"
        code, content_type, metrics = _get(f"{base}/metrics?x=1")
        assert code == 200 and content_type == CONTENT_TYPE
        assert 'clearml_colab_balance_cu{account="a"} 1.0' in metrics
        assert _get(f"{base}/")[0] == 404
        assert _get(f"{base}/healthz/extra")[0] == 404
    finally:
        server.stop()
    server.stop()  # idempotent
    with pytest.raises(OSError):
        _get(f"{base}/healthz")


def test_server_reports_unhealthy_pool_over_http() -> None:
    store = MetricsStore()
    server = ObservabilityServer("127.0.0.1", 0, store, stale_seconds=0.0)
    server.start()
    try:
        code, _, body = _get(f"http://127.0.0.1:{server.port}/healthz")
        assert code == 503 and json.loads(body)["status"] == "degraded"
    finally:
        server.stop()


# -- scaler integration --------------------------------------------------


def test_scaler_publishes_a_snapshot_after_each_tick(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session("cml-colab-l4-a1", "L4")],
        queues=[_queue("colab-p0", [])],
        enable_monitor=False,
    )
    store = MetricsStore(clock=lambda: clock.t)
    assert scaler._observability is None
    scaler.attach_observability(store)
    scaler.tick()
    code, body = store.health(120.0, now=clock.t)
    assert code == 200 and body["clearml_ok"] is True and body["colab_ok"] is True
    text = store.render()
    assert 'clearml_colab_active_sessions{account="default",tier="L4",managed="true"} 1' in text
    assert 'clearml_colab_queue_backlog{queue="colab-p0"} 0' in text
    assert "clearml_colab_last_tick_timestamp_seconds" in text

    # A skipped tick (Colab unreachable) only flips the Colab flag.
    cli.list_sessions.side_effect = ColabTransientError("SSLEOFError")
    clock.advance(5)
    scaler.tick()
    _, body = store.health(120.0, now=clock.t)
    assert body["colab_ok"] is False and body["last_tick_age_seconds"] == 5.0
    assert 'tier="L4",managed="true"} 1' in store.render()

    # A ClearML failure is reported before the tick aborts.
    cli.list_sessions.side_effect = None
    _api.workers.get_all.side_effect = ConnectionError("refused")
    with pytest.raises(ConnectionError):
        scaler.tick()
    assert store.health(120.0, now=clock.t)[0] == 503


def test_spin_up_and_recovery_counters(tmp_path: Path) -> None:
    clock = Clock()
    scaler, _cli, _api = make_scaler(tmp_path, clock, enable_monitor=False)
    scaler.state.sessions["cml-colab-l4-a1"] = {"account": "second", "tier": "L4"}
    scaler.state.recovered_orphans["parent"] = {"new_task_id": "clone-1", "attempt": 2}
    scaler.config.queue_tier_fallback = {"colab-p0": ["L4", "G4"]}
    actions = [
        ScalerAction("SPIN_UP", session_name="cml-colab-l4-a1"),
        ScalerAction("SPIN_UP_FAILED", queue="colab-p0"),
        ScalerAction("RECOVER_ORPHAN_TASK", task_id="clone-1"),
        ScalerAction("RECOVER_ORPHAN_TASK", task_id="reset-1"),
        ScalerAction("ORPHAN_RECOVERY_CAP_REACHED"),
        ScalerAction("SPIN_DOWN"),
    ]
    assert scaler._spin_up_counts(actions) == [
        ("second", "L4", "success"),
        ("unknown", "L4/G4", "failed"),
    ]
    assert scaler._recovery_counts(actions) == ["clone", "reset", "capped"]


def test_shutdown_stops_the_server_but_not_an_owned_store(tmp_path: Path) -> None:
    clock = Clock()
    scaler, _cli, _api = make_scaler(tmp_path, clock, enable_monitor=False)
    server = ObservabilityServer("127.0.0.1", _free_port())
    server.start()
    assert server._thread is not None and server._thread.is_alive()
    scaler.attach_observability(server)
    scaler.shutdown()
    assert server._thread is None
    with pytest.raises(OSError):
        _get(f"http://127.0.0.1:{server.port}/healthz")

    store = MetricsStore()
    scaler.attach_observability(store)  # a bare store has nothing to stop
    scaler.shutdown()
    store.record(TickSnapshot())  # still usable


# -- CLI wiring and the container probe ----------------------------------


def test_cli_starts_observability_only_in_daemon_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("scaler:\n  queues: [q0]\n", encoding="utf-8")
    port = _free_port()
    monkeypatch.setenv("COLAB_SCALER_METRICS_PORT", str(port))
    monkeypatch.setenv(
        "COLAB_SCALER_WEBHOOK_URL", "https://hooks.slack.com/services/T000/B000/secret-token"
    )
    scaler = MagicMock()
    captures: list[str] = []

    def run(fake: MagicMock, **kwargs: object) -> int:
        captures.append(str(fake._observability))
        captures.append(str(fake._webhooks))
        return 0

    monkeypatch.setattr(cli, "build_scaler", lambda cfg, **kwargs: scaler)
    monkeypatch.setattr(cli, "run", run)

    assert cli.main(["--config", str(config), "--once"]) == 0
    assert scaler.attach_observability.call_count == 0  # --once opens no socket
    assert cli.main(["--config", str(config), "--dry-run", "--once"]) == 0
    assert scaler.attach_observability.call_count == 0

    assert cli.main(["--config", str(config)]) == 0
    scaler.attach_observability.assert_called_once()
    server = scaler.attach_observability.call_args.args[0]
    assert server.port == port and server._thread is not None and server._thread.is_alive()
    try:
        assert _get(f"http://127.0.0.1:{port}/healthz")[0] == 200
    finally:
        server.stop()
    scaler.attach_webhooks.assert_called_once()
    alerter = scaler.attach_webhooks.call_args.args[0]
    assert alerter.format == "generic" and alerter.url.endswith("/secret-token")


def test_disabled_observability_attaches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COLAB_SCALER_METRICS_PORT", raising=False)
    monkeypatch.delenv("COLAB_SCALER_WEBHOOK_URL", raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("scaler:\n  queues: [q0]\n", encoding="utf-8")
    scaler = MagicMock()
    monkeypatch.setattr(cli, "build_scaler", lambda cfg, **kwargs: scaler)
    monkeypatch.setattr(cli, "run", lambda fake, **kwargs: 0)
    assert cli.main(["--config", str(config)]) == 0
    scaler.attach_observability.assert_not_called()
    scaler.attach_webhooks.assert_not_called()


def test_cli_reports_a_port_that_cannot_be_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("scaler:\n  queues: [q0]\n", encoding="utf-8")
    with socket.socket() as blocker:
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen()
        monkeypatch.setenv("COLAB_SCALER_METRICS_PORT", str(blocker.getsockname()[1]))
        monkeypatch.setenv("COLAB_SCALER_METRICS_BIND", "127.0.0.1")
        scaler = MagicMock()
        monkeypatch.setattr(cli, "build_scaler", lambda cfg, **kwargs: scaler)
        assert cli.main(["--config", str(config)]) == 1
    scaler.shutdown.assert_called_once()  # nothing is left running


def test_dockerfile_ships_a_healthcheck_that_tolerates_disabled_metrics() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3" in dockerfile
    assert 'CMD ["python3", "/usr/local/bin/colab-scaler-healthcheck"]' in dockerfile
    assert "COPY scripts/healthcheck.py /usr/local/bin/colab-scaler-healthcheck" in dockerfile
    # Zero-config liveness on loopback: the image enables the endpoints itself.
    assert "ENV COLAB_SCALER_METRICS_PORT=9108" in dockerfile
    assert "COLAB_SCALER_METRICS_BIND=127.0.0.1" in dockerfile
    assert "EXPOSE 9108" not in dockerfile  # no implied external bind
    # The defaults are set before the HEALTHCHECK directive that relies on them.
    assert dockerfile.index("ENV COLAB_SCALER_METRICS_PORT") < dockerfile.index(
        "\nHEALTHCHECK --interval"
    )


def test_metrics_server_binds_loopback_unless_told_otherwise(tmp_path: Path) -> None:
    """The endpoints have no auth, so the default must not be reachable off-box."""
    assert ScalerConfig().metrics_bind == "127.0.0.1"
    assert ScalerConfig().metrics_port == 0  # bare metal stays off until enabled
    loopback = load_config(write_yaml(tmp_path, "scaler:\n  metrics_port: 9108\n"), environ={})
    assert loopback.metrics_bind == "127.0.0.1"
    exposed = load_config(
        write_yaml(tmp_path, "scaler:\n  metrics_port: 9108\n  metrics_bind: 0.0.0.0\n"),
        environ={},
    )
    assert exposed.metrics_bind == "0.0.0.0"
    overridden = load_config(
        write_yaml(tmp_path, "scaler:\n  queues: [q0]\n"),
        environ={"COLAB_SCALER_METRICS_BIND": "0.0.0.0"},
    )
    assert overridden.metrics_bind == "0.0.0.0"


def _probe(port: str | None) -> int:
    env = dict(os.environ)
    env.pop("COLAB_SCALER_METRICS_PORT", None)
    if port is not None:
        env["COLAB_SCALER_METRICS_PORT"] = port
    return subprocess.run(
        [sys.executable, str(HEALTHCHECK)], env=env, capture_output=True, check=False
    ).returncode


def test_healthcheck_script(tmp_path: Path) -> None:
    assert _probe(None) == 0  # metrics disabled: always healthy
    assert _probe("0") == 0
    store = MetricsStore()
    server = ObservabilityServer("127.0.0.1", 0, store)
    server.start()
    try:
        assert _probe(str(server.port)) == 0  # startup grace
    finally:
        server.stop()
    assert _probe(str(server.port)) == 1  # nothing is listening any more

    unhealthy = ObservabilityServer("127.0.0.1", 0, stale_seconds=0.0)
    unhealthy.start()
    try:
        assert _probe(str(unhealthy.port)) == 1  # 503 is a failed probe
    finally:
        unhealthy.stop()


def test_metrics_config_validation() -> None:
    assert ScalerConfig().metrics_port == 0
    assert ScalerConfig().metrics_bind == "127.0.0.1"
    assert ScalerConfig().health_stale_seconds == 120.0
    with pytest.raises(ConfigError, match="metrics_port"):
        _make_config(metrics_port=65536)
    with pytest.raises(ConfigError, match="metrics_port"):
        _make_config(metrics_port=-1)
    with pytest.raises(ConfigError, match="health_stale_seconds"):
        _make_config(health_stale_seconds=0)
    assert _make_config(metrics_port=9100).metrics_port == 9100


def test_metrics_omit_pool_totals_until_every_account_reported() -> None:
    # Cold start: primary answered 0.0 CU, secondary failed, so no total exists.
    state = SimpleNamespace(
        sessions={},
        account_usage={"primary": {"balance": 0.0, "usage_rate": 1.5}},
        last_usage=None,
    )

    def publish(source: SimpleNamespace, accounts_total: int) -> None:
        store.record(
            snapshot_from_pool(
                state=source,
                sessions=[],
                managed=[],
                external=[],
                queues={},
                accounts_total=accounts_total,
            )
        )

    store = MetricsStore(clock=lambda: 1000.0)
    publish(state, 2)
    text = store.render()
    assert 'clearml_colab_balance_cu{account="primary"} 0.0' in text
    assert 'clearml_colab_usage_rate_cu_hr{account="primary"} 1.5' in text
    # The two total families are absent entirely, not reported as zero.
    assert "clearml_colab_balance_total_cu" not in text
    assert "clearml_colab_usage_rate_total_cu_hr" not in text

    # Once the second account reports, the totals come back.
    state.account_usage["secondary"] = {"balance": 950.26, "usage_rate": 4.0}
    publish(state, 2)
    text = store.render()
    assert "clearml_colab_balance_total_cu 950.26" in text
    assert "clearml_colab_usage_rate_total_cu_hr 5.5" in text

    # Single-account pools are never gated.
    single = SimpleNamespace(
        sessions={}, account_usage={}, last_usage={"balance": 7.0, "usage_rate": 1.0}
    )
    publish(single, 1)
    assert "clearml_colab_balance_total_cu 7.0" in store.render()
