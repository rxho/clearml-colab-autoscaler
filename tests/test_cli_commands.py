from __future__ import annotations

import io
import json
import re
import time
from contextlib import redirect_stdout
from ipaddress import ip_address
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from clearml_colab_autoscaler import __version__, cli, doctor
from clearml_colab_autoscaler.colab_cli import ColabSession, ColabTransientError, ColabUsage
from clearml_colab_autoscaler.config import load_config

PUBLIC = "https://clearml.example.test"
NS = SimpleNamespace


class _Response:
    """Minimal ``urlopen`` result for a successful probe."""

    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def write_config(tmp_path: Path, extra: str = "", root_extra: str = "") -> Path:
    """A valid config; ``extra`` extends the ``scaler`` section."""
    path = tmp_path / "config.yaml"
    path.write_text(
        f"worker_api_server: {PUBLIC}\n"
        f"worker_web_server: {PUBLIC}\n"
        f"worker_files_server: {PUBLIC}\n" + root_extra + "colab:\n"
        "  bin: colab\n"
        "pools:\n"
        "  - name: main\n"
        "    queues: [alpha, beta]\n"
        "    tiers: [L4, T4]\n"
        "scaler:\n"
        f"  state_dir: {tmp_path / 'state'}\n" + extra,
        encoding="utf-8",
    )
    return path


def load_isolated(path: str) -> Any:
    return load_config(path, environ={})


def run_json(argv: list[str]) -> tuple[int, Any]:
    out = io.StringIO()
    with redirect_stdout(out):
        code = cli.main([*argv, "--json"])
    return code, json.loads(out.getvalue())


# -- argument parsing and backward compatibility -------------------------


def test_legacy_flag_invocation_is_the_run_subcommand() -> None:
    flags = ["--config", "/config/config.yaml", "--dry-run", "--once", "--poll-interval", "5"]
    legacy = vars(cli.parse_args(flags))
    explicit = vars(cli.parse_args(["run", *flags]))
    assert legacy == explicit
    assert legacy["command"] == "run"
    assert legacy["config"] == "/config/config.yaml"
    assert legacy["dry_run"] is True and legacy["once"] is True
    assert legacy["poll_interval"] == 5.0


def test_bare_invocation_still_demands_a_config() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.parse_args([])
    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["-h"],
        ["run", "--help"],
        ["auth", "--help"],
        ["auth", "login", "--help"],
        ["init-queues", "--help"],
        ["doctor", "--help"],
        ["status", "--help"],
    ],
)
def test_help_exits_cleanly(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)
    assert excinfo.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_toplevel_help_lists_every_subcommand(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = cli.build_parser().format_help()
    for command in ("run", "auth", "init-queues", "doctor", "status"):
        assert command in text
    assert "--config config.yaml" in text  # the legacy form is documented
    with pytest.raises(SystemExit):
        cli.parse_args(["run", "--help"])
    run_help = capsys.readouterr().out
    for flag in ("--config", "--dry-run", "--once", "--poll-interval"):
        assert flag in run_help


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"clearml-colab-autoscaler {__version__}"


def test_auth_without_login_is_an_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.parse_args(["auth"])
    assert excinfo.value.code != 0


def test_run_subcommand_uses_the_same_scaler_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path)
    scaler = MagicMock()
    captured: dict[str, Any] = {}

    def build(cfg: Any, **kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return scaler

    monkeypatch.setattr(cli, "build_scaler", build)
    assert cli.main(["run", "--config", str(config), "--dry-run", "--once"]) == 0
    assert captured == {"dry_run": True, "async_spin_up": False}
    scaler.tick.assert_called_once_with()
    scaler.shutdown.assert_called_once_with()


# -- init-queues ---------------------------------------------------------


def _api(existing: list[str]) -> MagicMock:
    api = MagicMock()
    api.queues.get_all.return_value = NS(queues=[NS(name=name, id=name) for name in existing])
    return api


def test_init_queues_creates_only_missing_queues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path, "  enable_gpu_upgrade: true\n  upgrade_queue: upgrade-q\n")
    api = _api(["alpha", "unrelated"])
    monkeypatch.setattr(cli, "make_api_client", lambda cfg: api)
    assert cli.main(["init-queues", "--config", str(config)]) == 0
    created = [call.kwargs["name"] for call in api.queues.create.call_args_list]
    assert created == ["beta", "upgrade-q"]
    assert "created: 2, already_present: 1" in capsys.readouterr().out

    api = _api(["alpha", "beta"])
    monkeypatch.setattr(cli, "make_api_client", lambda cfg: api)
    assert cli.main(["init-queues", "--config", str(config), "--dry-run"]) == 0
    api.queues.create.assert_not_called()
    assert "would create: 1, already_present: 2" in capsys.readouterr().out


def test_init_queues_reports_api_and_config_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path)
    api = MagicMock()
    api.queues.get_all.side_effect = RuntimeError("denied")
    monkeypatch.setattr(cli, "make_api_client", lambda cfg: api)
    assert cli.main(["init-queues", "--config", str(config)]) == 1
    api.queues.create.assert_not_called()

    broken = tmp_path / "broken.yaml"
    broken.write_text("scaler:\n  nope: 1\n", encoding="utf-8")
    assert cli.main(["init-queues", "--config", str(broken)]) == 2


# -- doctor --------------------------------------------------------------


class FakeColabCLI:
    instances: list[FakeColabCLI] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.usage = ColabUsage(87.53, 4.66, 2)
        self.sessions = [
            ColabSession("cml-colab-l4-a1", "ep1", "L4", "standard", "GPU"),
            ColabSession("manual-l4", "ep2", "L4", "standard", "GPU"),
        ]
        self.usage_error: Exception | None = None
        FakeColabCLI.instances.append(self)

    def get_usage(self, timeout: float = 0) -> ColabUsage:
        if self.usage_error is not None:
            raise self.usage_error
        return self.usage

    def list_sessions(self, timeout: float = 0) -> list[ColabSession]:
        return list(self.sessions)


@pytest.fixture
def doctor_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    FakeColabCLI.instances = []
    env: dict[str, Any] = {
        "api": _api(["alpha", "beta", "other"]),
        "url_status": {},
        "run_result": NS(returncode=0, stdout="Version: 0.8.0\n", stderr=""),
    }
    env["api"].workers.get_all.return_value = NS(workers=[])

    def probe(url: str, timeout: float) -> tuple[str, str]:
        status = env["url_status"].get(url, doctor.PASS)
        return status, f"{url}: probed"

    monkeypatch.setattr(doctor, "load_config", load_isolated)
    monkeypatch.setattr(cli, "make_api_client", lambda cfg: env["api"])
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(doctor.subprocess, "run", lambda *a, **k: env["run_result"])
    monkeypatch.setattr(doctor, "_probe_url", probe)
    monkeypatch.setattr(doctor, "ColabCLI", FakeColabCLI)
    return env


def _doctor(argv: list[str]) -> tuple[int, dict[str, dict[str, str]]]:
    code, rows = run_json(argv)
    return code, {row["name"]: row for row in rows}


def test_doctor_passes_on_a_healthy_setup(
    tmp_path: Path, doctor_env: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path)
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 0
    assert {name: row["status"] for name, row in rows.items()} == {
        "config": doctor.PASS,
        "state_dir": doctor.PASS,
        "colab_bin": doctor.PASS,
        "clearml_api": doctor.PASS,
        "clearml_queues": doctor.PASS,
        "pools": doctor.PASS,
        "worker_api_url": doctor.PASS,
        "worker_web_url": doctor.PASS,
        "worker_files_url": doctor.PASS,
        "colab_account[default]": doctor.PASS,
    }
    assert (tmp_path / "state").is_dir()
    assert not (tmp_path / "state" / ".doctor-write-probe").exists()
    assert rows["colab_bin"]["detail"].endswith("Version: 0.8.0")

    assert cli.main(["doctor", "--config", str(config)]) == 0
    table = capsys.readouterr().out
    assert table.startswith("STATUS")
    assert "balance 87.53 CU" in table
    assert "1 managed, 1 unmanaged" in table


def test_doctor_orders_failures_first_and_shows_hints(
    tmp_path: Path, doctor_env: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path)
    doctor_env["api"] = _api(["alpha"])
    assert cli.main(["doctor", "--config", str(config)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[2].startswith(doctor.FAIL)
    assert "missing queues: beta" in lines[2]
    assert "Run: clearml-colab-autoscaler init-queues --config <path>" in lines[2]


def test_doctor_stops_at_a_broken_config(tmp_path: Path, doctor_env: dict[str, Any]) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("scaler:\n  max_workers: 0\n", encoding="utf-8")
    results = doctor.run_doctor(str(broken))
    assert [result.name for result in results] == ["config"]
    assert results[0].status == doctor.FAIL and "max_workers" in results[0].detail
    doctor_env["api"].queues.get_all.assert_not_called()


def test_doctor_warns_about_local_only_worker_urls(
    tmp_path: Path, doctor_env: dict[str, Any]
) -> None:
    # A private address is built at runtime so no literal is stored in the repo.
    private_ip = str(ip_address(3232235521))
    config = write_config(
        tmp_path,
        root_extra=(
            "worker_api_server: http://apiserver:8008\n"
            f"worker_web_server: http://{private_ip}:8080\n"
        ),
    )
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 0  # a warning never fails the run
    assert rows["worker_api_url"]["status"] == doctor.WARN
    assert rows["worker_web_url"]["status"] == doctor.WARN
    assert rows["worker_files_url"]["status"] == doctor.PASS
    assert "cannot reach" in rows["worker_api_url"]["hint"]
    assert doctor._looks_internal("localhost") and doctor._looks_internal("db.internal")
    assert not doctor._looks_internal("clearml.example.test")


def test_doctor_fails_when_a_worker_url_is_unreachable(
    tmp_path: Path, doctor_env: dict[str, Any]
) -> None:
    unreachable = "https://clearml.example.test/x"
    config = write_config(tmp_path, root_extra=f"worker_api_server: {unreachable}\n")
    doctor_env["url_status"][unreachable] = doctor.FAIL
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 1
    assert rows["worker_api_url"]["status"] == doctor.FAIL
    assert rows["worker_web_url"]["status"] == doctor.PASS


def test_unconfigured_worker_urls_fall_back_and_warn(
    tmp_path: Path, doctor_env: dict[str, Any]
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "api_server: http://apiserver:8008\n"
        "colab:\n"
        "  bin: colab\n"
        "pools:\n"
        "  - name: main\n"
        "    queues: [alpha]\n"
        "    tiers: [L4]\n"
        "scaler:\n"
        f"  state_dir: {tmp_path / 'state'}\n",
        encoding="utf-8",
    )
    code, rows = _doctor(["doctor", "--config", str(path)])
    assert code == 0
    assert rows["worker_api_url"]["status"] == doctor.WARN
    assert "not set" in rows["worker_api_url"]["detail"]


def test_url_probe_accepts_client_errors_but_not_server_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error
    import urllib.request

    def fake_open(url: str, timeout: float = 0) -> Any:
        if url.endswith("/auth"):
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
        if url.endswith("/boom"):
            raise urllib.error.HTTPError(url, 503, "Unavailable", {}, None)
        if url.endswith("/down"):
            raise urllib.error.URLError("connection refused")
        return _Response(200)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    probe = doctor._probe_url
    assert probe("https://h.test/auth", 1) == (
        doctor.PASS,
        "https://h.test/auth: HTTP 401 (reachable)",
    )
    assert probe("https://h.test/boom", 1) == (doctor.FAIL, "https://h.test/boom: HTTP 503")
    assert probe("https://h.test/down", 1) == (
        doctor.FAIL,
        "https://h.test/down: unreachable (connection refused)",
    )
    assert probe("https://h.test/ok", 1) == (
        doctor.PASS,
        "https://h.test/ok: HTTP 200 (reachable)",
    )


def test_doctor_account_with_missing_credentials_points_at_auth_login(
    tmp_path: Path, doctor_env: dict[str, Any]
) -> None:
    credentials = tmp_path / "creds" / "second.json"
    config = write_config(
        tmp_path,
        f"colab:\n  accounts:\n    - name: second\n      credentials_file: {credentials}\n",
    )
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 1
    assert rows["colab_account[second]"]["status"] == doctor.FAIL
    assert rows["colab_account[second]"]["hint"] == (
        f"Run: clearml-colab-autoscaler auth login --out {credentials}"
    )


def test_doctor_account_usage_failure_and_low_balance(
    tmp_path: Path, doctor_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials = tmp_path / "second.json"
    credentials.write_text("{}", encoding="utf-8")
    config = write_config(
        tmp_path,
        f"colab:\n  accounts:\n    - name: second\n      credentials_file: {credentials}\n",
    )
    original_init = FakeColabCLI.__init__
    behaviour: dict[str, Any] = {
        "error": ColabTransientError("invalid authentication credentials"),
        "balance": 600.0,
    }

    def init(self: FakeColabCLI, **kwargs: Any) -> None:
        original_init(self, **kwargs)
        self.usage_error = behaviour["error"]
        self.usage = ColabUsage(behaviour["balance"], 1.0, 1)

    monkeypatch.setattr(FakeColabCLI, "__init__", init)

    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 1
    assert rows["colab_account[second]"]["status"] == doctor.FAIL
    assert "invalid authentication credentials" in rows["colab_account[second]"]["detail"]
    kwargs = FakeColabCLI.instances[-1].kwargs
    assert kwargs["credentials_file"] == str(credentials)
    assert kwargs["account_name"] == "second"
    assert kwargs["auth_mode"] == "adc"

    behaviour.update(error=None, balance=12.0)
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 0
    assert rows["colab_account[second]"]["status"] == doctor.WARN

    behaviour.update(balance=600.0)
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 0
    assert rows["colab_account[second]"]["status"] == doctor.PASS


def test_doctor_colab_binary_must_be_runnable(
    tmp_path: Path, doctor_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 1 and rows["colab_bin"]["status"] == doctor.FAIL
    assert "not on PATH" in rows["colab_bin"]["detail"]

    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/colab")
    doctor_env["run_result"] = NS(returncode=127, stdout="", stderr="not found")
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 1 and rows["colab_bin"]["status"] == doctor.FAIL


def test_doctor_fails_when_clearml_is_unreachable(
    tmp_path: Path, doctor_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(tmp_path)
    monkeypatch.setattr(cli, "make_api_client", MagicMock(side_effect=ConnectionError("refused")))
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 1
    assert "refused" in rows["clearml_api"]["detail"]
    assert "clearml_queues" not in rows  # that check needs the API client


def test_doctor_state_dir_must_be_writable(tmp_path: Path, doctor_env: dict[str, Any]) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file", encoding="utf-8")
    config = write_config(tmp_path)
    config.write_text(
        config.read_text().replace(str(tmp_path / "state"), str(blocker / "state")),
        encoding="utf-8",
    )
    code, rows = _doctor(["doctor", "--config", str(config)])
    assert code == 1 and rows["state_dir"]["status"] == doctor.FAIL


# -- status --------------------------------------------------------------


def _status_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    now_ms = time.time() * 1000
    api = MagicMock()
    api.workers.get_all.return_value = NS(
        workers=[
            NS(
                id="cml-colab:gpu:L4:cml-colab-l4-a1",
                task=NS(id="task-1"),
                last_report_time=now_ms - 2000,
            ),
            NS(id="cml-colab:gpu:T4:cml-colab-t4-b2", task=None, last_report_time=now_ms - 2000),
            NS(id="external-gpu:gpu0", task=NS(id="task-2"), last_report_time=now_ms - 2000),
            NS(
                id="cml-colab:gpu:L4:cml-colab-l4-old",
                task=None,
                last_report_time=now_ms - 3600_000,
            ),
        ]
    )
    api.queues.get_all.return_value = NS(
        queues=[NS(name="alpha", entries=[1, 2, 3]), NS(name="beta", entries=[])]
    )
    api.tasks.get_by_id.return_value = NS(name="train run")
    monkeypatch.setattr(cli, "make_api_client", lambda cfg: api)
    monkeypatch.setattr(doctor, "load_config", load_isolated)
    monkeypatch.setattr(doctor, "ColabCLI", FakeColabCLI)
    FakeColabCLI.instances = []
    return {"api": api}


def test_status_prints_a_read_only_fleet_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path)
    env = _status_env(monkeypatch)
    assert cli.main(["status", "--config", str(config)]) == 0
    table = capsys.readouterr().out
    assert "cml-colab:gpu:L4:cml-colab-l4-a1" in table
    assert "BUSY" in table and "IDLE" in table and "OFFLINE" in table
    assert "train run" in table
    assert "Backlog: alpha" in table
    # Read-only: nothing was created, enqueued, stopped, or written.
    env["api"].queues.create.assert_not_called()
    env["api"].tasks.stop.assert_not_called()
    env["api"].tasks.enqueue.assert_not_called()
    assert not (tmp_path / "state").exists()

    code, snapshot = run_json(["status", "--config", str(config)])
    assert code == 0 and snapshot["error"] is None
    assert snapshot["accounts"] == [
        {
            "name": "default",
            "enabled": True,
            "balance": 87.53,
            "usage_rate": 4.66,
            "active_assignments": 2,
            "managed_sessions": 1,
            "unmanaged_sessions": 1,
            "limits": "max_tpu 1",
            "error": None,
        }
    ]
    assert [
        (worker["id"], worker["managed"], worker["state"]) for worker in snapshot["workers"]
    ] == [
        ("cml-colab:gpu:L4:cml-colab-l4-a1", True, "BUSY"),
        ("cml-colab:gpu:T4:cml-colab-t4-b2", True, "IDLE"),
        ("external-gpu:gpu0", False, "BUSY"),
        ("cml-colab:gpu:L4:cml-colab-l4-old", True, "OFFLINE"),
    ]
    assert snapshot["queues"] == [
        {"name": "alpha", "pending": 3},
        {"name": "beta", "pending": 0},
    ]
    assert [(session["name"], session["managed"]) for session in snapshot["sessions"]] == [
        ("cml-colab-l4-a1", True),
        ("manual-l4", False),
    ]


def test_status_reports_account_and_clearml_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials = tmp_path / "second.json"
    credentials.write_text("{}", encoding="utf-8")
    config = write_config(
        tmp_path,
        "colab:\n  accounts:\n    - name: second\n"
        f"      credentials_file: {credentials}\n"
        "    - name: retired\n      enabled: false\n",
    )
    _status_env(monkeypatch)
    original_init = FakeColabCLI.__init__

    def failing(self: FakeColabCLI, **kwargs: Any) -> None:
        original_init(self, **kwargs)
        self.usage_error = ColabTransientError("could not refresh credentials")

    monkeypatch.setattr(FakeColabCLI, "__init__", failing)
    code, snapshot = run_json(["status", "--config", str(config)])
    assert code == 0 and snapshot["error"] is None
    by_name = {row["name"]: row for row in snapshot["accounts"]}
    assert by_name["second"]["error"] == "could not refresh credentials"
    assert by_name["second"]["balance"] is None
    assert by_name["retired"] == {"name": "retired", "enabled": False}
    assert snapshot["sessions"] == []  # a failed account lists nothing

    monkeypatch.setattr(cli, "make_api_client", MagicMock(side_effect=ConnectionError("refused")))
    code, snapshot = run_json(["status", "--config", str(config)])
    assert code == 1 and "refused" in snapshot["error"]


def test_status_rejects_a_broken_config(tmp_path: Path) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("scaler: []\n", encoding="utf-8")
    assert cli.main(["status", "--config", str(broken)]) == 2


def test_version_matches_the_package_metadata_and_changelog() -> None:
    root = Path(__file__).resolve().parents[1]
    # Read with a regex rather than tomllib, which only exists on 3.11+.
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(r'^version = "([^"]+)"$', pyproject, flags=re.MULTILINE)
    assert declared is not None
    assert declared.group(1) == __version__
    # The release workflow extracts this exact heading for the GitHub release.
    assert f"## [{__version__}]" in (root / "CHANGELOG.md").read_text(encoding="utf-8")
