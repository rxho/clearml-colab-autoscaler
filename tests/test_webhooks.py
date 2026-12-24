from __future__ import annotations

import json
import logging
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from clearml_colab_autoscaler.common import ScalerAction
from clearml_colab_autoscaler.config import ConfigError, load_config
from clearml_colab_autoscaler.redact import clear_registered_secrets, redact, redact_webhook_url
from clearml_colab_autoscaler.webhooks import WebhookAlerter, build_payload, severity_of
from test_config import _make_config
from test_scaler import Clock, make_scaler

URL = "https://hooks.slack.com/services/T0TEAM/B0BOT/secret-token-value"
STAMP = "2026-12-24T00:00:00+00:00"


class Response:
    def __init__(self, status: int = 200) -> None:
        self.status = status

    def __enter__(self) -> Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class State:
    """The two attributes of ScalerState that forwarding reads."""

    def __init__(
        self,
        *,
        balance: float | None = 100.0,
        recovered: dict[str, dict[str, Any]] | None = None,
        per_account: bool = False,
    ) -> None:
        self.account_usage = (
            {"a": {"balance": balance}} if per_account and balance is not None else {}
        )
        self.last_usage = {} if self.account_usage else {"balance": balance}
        self.recovered_orphans = recovered or {}


def _alerter(**overrides: Any) -> tuple[WebhookAlerter, list[dict[str, Any]], list[float]]:
    now = [1000.0]
    sent: list[dict[str, Any]] = []

    def send(request: Any, timeout: float = 0) -> Response:
        sent.append(
            {
                "url": request.full_url,
                "body": json.loads(request.data.decode("utf-8")),
                "type": request.get_header("Content-type"),
                "method": request.get_method(),
                "timeout": timeout,
            }
        )
        return Response()

    values: dict[str, Any] = {
        "cooldown_seconds": 600.0,
        "timeout": 4.0,
        "urlopen": send,
        "clock": lambda: now[0],
    }
    values.update(overrides)
    return WebhookAlerter(URL, **values), sent, now


def _texts(sent: list[dict[str, Any]]) -> list[str]:
    return [request["body"].get("text", "") for request in sent]


# -- payloads ------------------------------------------------------------


def test_payload_formats() -> None:
    details = {"session": "cml-colab-l4-a1", "balance": 4.5}
    assert build_payload("generic", "KIND", "warning", "text", details, STAMP) == {
        "event": "KIND",
        "severity": "warning",
        "summary": "text",
        "details": details,
        "timestamp": STAMP,
    }
    assert build_payload("generic", "KIND", "warning", "text", None, STAMP)["details"] == {}
    line = "[critical] KIND: text"
    assert build_payload("slack", "KIND", "critical", "text", details, STAMP) == {"text": line}
    assert build_payload("discord", "KIND", "critical", "text", details, STAMP) == {"content": line}
    assert build_payload("feishu", "KIND", "critical", "text", details, STAMP) == {
        "msg_type": "text",
        "content": {"text": line},
    }


def test_severity() -> None:
    assert severity_of("ORPHAN_RECOVERY_CAP_REACHED") == "critical"
    assert severity_of("BALANCE_LOW") == "critical"
    assert severity_of("RECOVER_ORPHAN_TASK") == "warning"
    assert severity_of("GPU_UNDERUTILIZED") == "warning"


@pytest.mark.parametrize("fmt", ["generic", "slack", "discord", "feishu"])
def test_alert_posts_json_in_the_configured_format(fmt: str) -> None:
    alerter, sent, _now = _alerter(fmt=fmt)
    assert alerter.alert("GPU_UNDERUTILIZED", "gpu at 3% for 20min", subject="w1") is True
    request = sent[0]
    assert request["url"] == URL
    assert request["method"] == "POST"
    assert request["type"] == "application/json"
    assert request["timeout"] == 4.0
    body = dict(request["body"])
    if fmt == "generic":
        assert body.pop("timestamp").endswith("+00:00")
        assert body == {
            "event": "GPU_UNDERUTILIZED",
            "severity": "warning",
            "summary": "gpu at 3% for 20min",
            "details": {},
        }
    else:
        assert body == build_payload(
            fmt, "GPU_UNDERUTILIZED", "warning", "gpu at 3% for 20min", {"session": "w1"}, STAMP
        )


# -- cooldown ------------------------------------------------------------


def test_cooldown_deduplicates_per_event_and_subject() -> None:
    alerter, sent, now = _alerter()
    assert alerter.alert("GPU_UNDERUTILIZED", "first", subject="w1") is True
    assert alerter.alert("GPU_UNDERUTILIZED", "again", subject="w1") is False  # cooling down
    assert alerter.alert("GPU_UNDERUTILIZED", "other worker", subject="w2") is True
    assert alerter.alert("SPIN_UP_FAILED", "other event", subject="w1") is True
    assert len(sent) == 3
    now[0] += 599.0
    assert alerter.alert("GPU_UNDERUTILIZED", "still hot", subject="w1") is False
    now[0] += 1.0
    assert alerter.alert("GPU_UNDERUTILIZED", "cooled", subject="w1") is True
    assert len(sent) == 4


def test_zero_cooldown_sends_every_time_and_empty_url_sends_nothing() -> None:
    alerter, sent, _now = _alerter(cooldown_seconds=0.0)
    for _ in range(3):
        assert alerter.alert("SPIN_UP_FAILED", "x", subject="q") is True
    assert len(sent) == 3
    assert WebhookAlerter("").alert("SPIN_UP_FAILED", "x") is False


# -- failure handling and redaction -------------------------------------


def test_delivery_failures_never_raise_and_rate_limit_attempts(
    caplog: pytest.CaptureFixture[str],
) -> None:
    attempts: list[str] = []

    def refused(request: Any, timeout: float = 0) -> Response:
        attempts.append(request.full_url)
        raise urllib.error.URLError(f"connection to {URL} refused")

    alerter = WebhookAlerter(URL, urlopen=refused, cooldown_seconds=60.0)
    with caplog.at_level(logging.WARNING):
        assert alerter.alert("SPIN_UP_FAILED", f"lane failed for {URL}") is False
        assert alerter.alert("SPIN_UP_FAILED", "again") is False  # cooldown still applies
    assert len(attempts) == 1
    log = caplog.text
    assert "secret-token-value" not in log
    assert "T0TEAM/B0BOT" not in log
    assert "https://hooks.slack.com/REDACTED" in log

    def rejected(request: Any, timeout: float = 0) -> Response:
        return Response(500)

    alerter = WebhookAlerter(URL, urlopen=rejected)
    with caplog.at_level(logging.WARNING):
        assert alerter.alert("SPIN_UP_FAILED", "x") is False
    assert "HTTP 500" in caplog.text


def test_configured_webhook_url_is_masked_wherever_it_appears(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(f"scaler:\n  queues: [q0]\n  webhook_url: {URL}\n", encoding="utf-8")
    try:
        loaded = load_config(config, environ={})
        assert loaded.webhook_url == URL  # kept intact for delivery
        assert redact(f"posting to {URL} now") == "posting to REDACTED now"
    finally:
        clear_registered_secrets()
    # Without the registry the pattern rule still drops the token in the path.
    assert redact(f"posting to {URL} now") == "posting to https://hooks.slack.com/REDACTED now"


@pytest.mark.parametrize(
    "url",
    [
        "https://hooks.slack.com/services/T0TEAM/B0BOT/secret-token-value",
        "https://discord.com/api/webhooks/123456789012345678/token-value-xyz",
        "https://open.feishu.cn/open-apis/bot/v2/hook/abcd-1234-efgh",
        "https://alerts.example.com/webhook/8f3a2b1c-secret",
        "https://alerts.example.com/hook/xyz?verify=1",
    ],
)
def test_webhook_urls_are_redacted_by_pattern(url: str) -> None:
    masked = redact(f"failed to reach {url} (timeout)")
    assert masked.startswith("failed to reach https")
    assert masked.endswith("/REDACTED (timeout)")
    path = url.split("/", 3)[-1]  # everything after the host
    assert path not in masked


def test_webhook_url_helper_and_ordinary_urls() -> None:
    assert redact_webhook_url("https://example.com/anything/at-all?x=1") == (
        "https://example.com/REDACTED"
    )
    assert redact_webhook_url("") == ""
    assert redact_webhook_url(None) == ""
    # Ordinary URLs in log lines are left alone.
    plain = "https://clearml.example.test/api/v2.0/queues.get_all"
    assert redact(f"GET {plain}") == f"GET {plain}"


# -- config --------------------------------------------------------------


def test_webhook_config_validation() -> None:
    defaults = _make_config()
    assert defaults.webhook_url == "" and defaults.webhook_format == "generic"
    assert defaults.webhook_cooldown_seconds == 1800.0
    assert defaults.webhook_timeout_seconds == 10.0
    with pytest.raises(ConfigError, match="webhook_url"):
        _make_config(webhook_url="ftp://example.com/hook")
    with pytest.raises(ConfigError, match="webhook_url"):
        _make_config(webhook_url="example.com/hook/x")
    with pytest.raises(ConfigError, match="webhook_format"):
        _make_config(webhook_format="teams")
    with pytest.raises(ConfigError, match="webhook_cooldown_seconds"):
        _make_config(webhook_cooldown_seconds=-1)
    with pytest.raises(ConfigError, match="webhook_timeout_seconds"):
        _make_config(webhook_timeout_seconds=0)
    try:
        config = _make_config(
            webhook_url="https://example.com/hook/x",
            webhook_format=" Feishu ",
            webhook_cooldown_seconds=5,
            webhook_timeout_seconds=2,
        )
        alerter = WebhookAlerter.from_config(config)
    finally:
        clear_registered_secrets()
    assert alerter.format == "feishu" and alerter.url == "https://example.com/hook/x"
    assert alerter.cooldown_seconds == 5.0 and alerter.timeout == 2.0


# -- forwarding from the scaler ------------------------------------------


def test_forward_tick_maps_monitor_alerts() -> None:
    alerter, sent, _now = _alerter(fmt="slack")
    alerts = [
        {"kind": "WARM_GPU_IDLE_SCHEDULING_FAULT", "session": "w1", "detail": "idle 30min"},
        {"kind": "WARM_GPU_IDLE_DEMAND_DROUGHT", "session": "w2", "detail": "no work"},
        {"kind": "GPU_UNDERUTILIZED", "session": "w3", "detail": "3% util"},
        {"kind": "SOMETHING_ELSE", "session": "w4", "detail": "not forwarded"},
    ]
    kinds = alerter.forward_tick([], State(), monitor_alerts=alerts, min_cu_balance=50.0)
    assert kinds == [
        "WARM_GPU_IDLE_SCHEDULING_FAULT",
        "WARM_GPU_IDLE_DEMAND_DROUGHT",
        "GPU_UNDERUTILIZED",
    ]
    assert _texts(sent) == [
        "[warning] WARM_GPU_IDLE_SCHEDULING_FAULT: idle 30min",
        "[warning] WARM_GPU_IDLE_DEMAND_DROUGHT: no work",
        "[warning] GPU_UNDERUTILIZED: 3% util",
    ]


def test_forward_tick_balance_alert() -> None:
    line = "[critical] BALANCE_LOW: total compute-unit balance 3.00 is below min_cu_balance 10.00"
    alerter, sent, _now = _alerter(fmt="slack")
    assert alerter.forward_tick([], State(balance=3.0), min_cu_balance=10.0) == ["BALANCE_LOW"]
    assert _texts(sent) == [line]

    # Summed across accounts for a multi-account pool.
    alerter, sent, _now = _alerter(fmt="slack")
    state = State(per_account=True, balance=3.0)
    assert alerter.forward_tick([], state, min_cu_balance=10.0) == ["BALANCE_LOW"]

    # Not below the floor, no floor configured, or no reading at all.
    for balance, floor in ((100.0, 10.0), (3.0, 0.0), (None, 10.0)):
        alerter, sent, _now = _alerter()
        assert alerter.forward_tick([], State(balance=balance), min_cu_balance=floor) == []
        assert sent == []

    alerter, sent, _now = _alerter()
    alerter.forward_tick([], State(balance=3.0), min_cu_balance=10.0)
    details = sent[0]["body"]["details"]
    assert details == {"balance": 3.0, "min_cu_balance": 10.0}
    assert details["balance"] == 3.0  # numbers stay numbers in the generic payload


def test_forward_tick_maps_lifecycle_actions() -> None:
    alerter, sent, _now = _alerter()
    state = State(
        recovered={
            "parent": {"new_task_id": "clone-1", "attempt": 2},
            "reset-1": {"new_task_id": "reset-1", "attempt": 1},
        }
    )
    actions = [
        ScalerAction(
            "RECOVER_ORPHAN_TASK", task_id="clone-1", session_name="s1", detail="cloned to clone-1"
        ),
        ScalerAction(
            "RECOVER_ORPHAN_TASK", task_id="reset-1", session_name="s1", detail="requeued reset-1"
        ),
        ScalerAction("ORPHAN_RECOVERY_CAP_REACHED", task_id="clone-3", detail="cap reached"),
        ScalerAction("SPIN_UP_FAILED", queue="gpu-mid-p1", detail="all tiers failed"),
        ScalerAction("SPIN_UP", session_name="s2", detail="allocated"),
        ScalerAction("SESSION_GONE", detail="ignored"),
    ]
    kinds = alerter.forward_tick(actions, state)
    assert kinds == [
        "RECOVER_ORPHAN_TASK",
        "RECOVER_ORPHAN_TASK",
        "ORPHAN_RECOVERY_CAP_REACHED",
        "SPIN_UP_FAILED",
    ]
    bodies = [request["body"] for request in sent]
    assert [body["summary"] for body in bodies] == [
        "clone recovery: cloned to clone-1",
        "reset recovery: requeued reset-1",
        "cap reached",
        "all tiers failed",
    ]
    assert [body["severity"] for body in bodies] == ["warning", "warning", "critical", "warning"]
    assert all(body["timestamp"].endswith("+00:00") for body in bodies)
    # Two recoveries on one session are two tasks, so both are delivered.
    assert bodies[0]["details"] == {"subject": "clone-1"}
    assert bodies[3]["details"] == {"subject": "gpu-mid-p1"}


def test_forward_tick_repeats_are_cooled_down() -> None:
    alerter, sent, _now = _alerter()
    actions = [ScalerAction("SPIN_UP_FAILED", queue="q", detail="same queue")]
    assert alerter.forward_tick(actions, State()) == ["SPIN_UP_FAILED"]
    assert alerter.forward_tick(actions, State()) == []  # every tick, same failure
    assert len(sent) == 1


def test_forward_tick_never_raises() -> None:
    alerter, _sent, _now = _alerter()

    def boom(request: Any, timeout: float = 0) -> Response:
        raise RuntimeError("socket exploded")

    alerter._urlopen = boom
    assert alerter.forward_tick([ScalerAction("SPIN_UP_FAILED", queue="q")], State()) == []
    # Malformed input is dropped rather than propagated into the reconcile loop.
    assert alerter.forward_tick([], State(), monitor_alerts=[{"kind": 5}]) == []  # type: ignore[list-item]


def test_scaler_forwards_alerts_after_a_tick(tmp_path: Path) -> None:
    clock = Clock()
    scaler, _cli, _api = make_scaler(
        tmp_path, clock, sessions=[], workers=[], queues=[], enable_monitor=False
    )
    assert scaler._webhooks is None
    alerter, sent, _now = _alerter(fmt="slack")
    scaler.attach_webhooks(alerter)
    scaler.state.last_usage = {"balance": 10.0}
    scaler.state.recovered_orphans["p"] = {
        "new_task_id": "c",
        "attempt": 2,
        "recovered_at": clock.t,
    }
    scaler.tick()
    # Nothing in this tick is alert-worthy, so nothing is sent.
    assert sent == []

    kinds = alerter.forward_tick(
        [ScalerAction("RECOVER_ORPHAN_TASK", task_id="c", detail="cloned p to c")],
        scaler.state,
        min_cu_balance=50.0,
    )
    assert kinds == ["BALANCE_LOW", "RECOVER_ORPHAN_TASK"]
    assert [request["body"]["text"] for request in sent] == [
        "[critical] BALANCE_LOW: total compute-unit balance 10.00 is below min_cu_balance 50.00",
        "[warning] RECOVER_ORPHAN_TASK: clone recovery: cloned p to c",
    ]


def test_cold_start_partial_accounts_do_not_fire_balance_low() -> None:
    """Tick 1: `primary` answers 0.0 CU, `secondary` fails, no total exists yet."""
    alerter, sent, _now = _alerter(cooldown_seconds=0.0)
    cold = State(balance=0.0, per_account=True)
    assert cold.account_usage == {"a": {"balance": 0.0}} and cold.last_usage == {}

    # Two accounts configured, one reported: the sum is not a pool total.
    assert alerter.forward_tick([], cold, min_cu_balance=10.0, accounts_total=2) == []
    assert sent == []
    # Without the account count the old behaviour is kept.
    assert alerter.forward_tick([], cold, min_cu_balance=10.0) == ["BALANCE_LOW"]
    # A complete per-account set is a valid total.
    complete = State(balance=0.0, per_account=True)
    complete.account_usage["b"] = {"balance": 950.0}
    assert alerter.forward_tick([], complete, min_cu_balance=10.0, accounts_total=2) == []


def test_pool_balance_prefers_the_validated_total() -> None:
    alerter, _sent, _now = _alerter(cooldown_seconds=0.0)
    state = State(balance=950.26, per_account=True)
    state.last_usage = {"balance": 950.26}
    # `last_usage` wins over the partial per-account sum even with a count given.
    assert alerter._pool_balance(state, accounts_total=2) == 950.26
    assert alerter._pool_balance(State(balance=0.0, per_account=True), 2) is None
    assert alerter._pool_balance(State(balance=None, per_account=True), 2) is None
