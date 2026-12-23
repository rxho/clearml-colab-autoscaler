from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from clearml_colab_autoscaler.colab_cli import (
    DEFAULT_LIST_TIMEOUT,
    DEFAULT_STOP_TIMEOUT,
    ColabAllocationError,
    ColabCLI,
    ColabCommandError,
    ColabTimeoutError,
    ColabTransientError,
    ColabUsage,
    parse_sessions,
    parse_usage,
)

SESSIONS = """
[colab] A new version of google-colab-cli is available.

[cml-colab-l4-a1b2c3] ep123 | Hardware: L4 | Shape: standard | Variant: GPU
[manual-l4] ep999 | Hardware: L4 | Shape: highmem | Variant: GPU

[colab] No active sessions found on server.
"""


class FakeProc:
    def __init__(
        self,
        stdout: str = "",
        stderr: str = "",
        code: int = 0,
        *,
        timeout_once: bool = False,
    ) -> None:
        self.pid = 4321
        self.returncode = code
        self.stdout = stdout
        self.stderr = stderr
        self.timeout_once = timeout_once
        self.communicate_timeouts: list[float | None] = []
        self.killed = False

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        self.communicate_timeouts.append(timeout)
        if self.timeout_once:
            self.timeout_once = False
            raise subprocess.TimeoutExpired(cmd="colab", timeout=timeout or 0)
        return self.stdout, self.stderr

    def poll(self) -> int | None:
        # A timed-out child is still alive until the caller kills the group.
        if self.killed:
            return self.returncode
        if self.timeout_once or self.communicate_timeouts:
            return None
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode if self.returncode is not None else 0


def test_parser_ignores_banners_and_blank_lines() -> None:
    sessions = parse_sessions(SESSIONS)
    assert [session.name for session in sessions] == ["cml-colab-l4-a1b2c3", "manual-l4"]
    assert sessions[0].hardware == "L4"
    assert sessions[0].endpoint_id == "ep123"
    assert sessions[0].shape == "standard"
    assert sessions[0].variant == "GPU"
    assert sessions[1].hardware == "L4"


def test_empty_success_banner_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(stdout="[colab] No active sessions found on server.\n", code=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    assert ColabCLI().list_sessions() == []
    assert proc.communicate_timeouts == [DEFAULT_LIST_TIMEOUT]


def test_nonzero_sessions_is_transient_not_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(stderr="SSLEOFError: connection dropped", code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabTransientError, match="SSLEOFError"):
        ColabCLI().list_sessions()


def test_create_session_has_no_kill_timeout_and_disables_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        return FakeProc(stdout="[colab] Session READY.\n", code=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    result = ColabCLI().create_session("cml-colab-l4-abc123", "L4")
    assert result.returncode == 0
    assert seen["cmd"] == ["colab", "--auth=adc", "new", "-s", "cml-colab-l4-abc123", "--gpu", "L4"]
    assert seen["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "0"  # type: ignore[index]


def test_create_session_timeout_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(stdout="ready\n", code=0)

    def popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    ColabCLI().create_session("cml-colab-t4-abc123", "T4", high_mem=True)
    assert proc.communicate_timeouts == [None]


def test_high_mem_flag_is_appended(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        seen["cmd"] = cmd
        return FakeProc(code=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    ColabCLI().create_session("cml-colab-t4-abc123", "T4", high_mem=True)
    assert seen["cmd"][-1] == "--high-mem"


@pytest.mark.parametrize(
    "stderr",
    [
        "HTTP 412",
        "429 Too Many Requests",
        "QUOTA_DENIED",
        "DENYLISTED",
        "UNAVAILABLE",
        "ReadTimeout",
    ],
)
def test_capacity_markers_are_allocation_errors(
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
) -> None:
    proc = FakeProc(stderr=stderr, code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabAllocationError):
        ColabCLI().create_session("cml-colab-l4-abc123", "L4")


@pytest.mark.parametrize(
    "stderr",
    [
        "SSLEOFError: connection dropped",
        "SSLError: handshake failed",
        "ConnectionError: reset",
        "Max retries exceeded",
        "RemoteDisconnected",
    ],
)
def test_create_session_network_errors_are_transient(
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
) -> None:
    proc = FakeProc(stderr=stderr, code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabTransientError, match="SSLEOF|SSLError|ConnectionError|retries|Remote"):
        ColabCLI().create_session("cml-colab-l4-abc123", "L4")


def test_allocation_marker_wins_over_transient_text(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(stderr="HTTP 503\nSSLEOFError: eof", code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabAllocationError):
        ColabCLI().create_session("cml-colab-l4-abc123", "L4")


def test_long_create_error_keeps_the_exception_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [f"rich-frame-{index} " + ("x" * 40) for index in range(30)]
    lines.append("SSLEOFError: eof")
    blob = "\n".join(lines)
    assert len(blob) > 400
    proc = FakeProc(stderr=blob, code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabTransientError, match="SSLEOFError") as caught:
        ColabCLI().create_session("cml-colab-l4-abc123", "L4")
    assert len(str(caught.value)) <= 400
    assert "rich-frame-0" not in str(caught.value)


def test_allocation_errors_are_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(stderr="HTTP 503 TooManyAssignmentsError", code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabAllocationError, match="REDACTED|503"):
        ColabCLI().create_session("cml-colab-l4-abc123", "L4")


def test_parse_usage_and_get_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    text = (
        "[colab] A new version of google-colab-cli is available.\n"
        "Current balance: 2037.37 compute units\n"
        "Usage rate: 6.78/hr\n"
        "Active assignments: 3\n"
    )
    usage = parse_usage(text)
    assert usage == ColabUsage(balance=2037.37, usage_rate=6.78, active_assignments=3)

    coarse = parse_usage(
        "CURRENT BALANCE: 40 compute units\nUSAGE RATE: 2/HR\nACTIVE ASSIGNMENTS: 0\n"
    )
    assert coarse == ColabUsage(balance=40.0, usage_rate=2.0, active_assignments=0)

    with pytest.raises(ColabTransientError, match="usage rate"):
        parse_usage("Current balance: 12 compute units\n")

    proc = FakeProc(stdout=text, code=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    assert ColabCLI().get_usage() == usage
    assert proc.communicate_timeouts == [DEFAULT_LIST_TIMEOUT]

    failed = FakeProc(stderr="colab: usage unavailable", code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: failed)
    with pytest.raises(ColabTransientError):
        ColabCLI().get_usage()


def test_stop_uses_explicit_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(stdout="[colab] Session terminated.\n", code=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    ColabCLI().stop_session("cml-colab-l4-abc123")
    assert proc.communicate_timeouts == [DEFAULT_STOP_TIMEOUT]


def test_exec_kills_process_group_on_os_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    proc = FakeProc(timeout_once=True)
    killed: dict[str, int] = {}
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    monkeypatch.setattr(
        "clearml_colab_autoscaler.colab_cli.os.killpg",
        lambda pid, sig: killed.update(pid=pid, sig=sig),
    )
    script = tmp_path / "hb.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    with pytest.raises(ColabTimeoutError):
        ColabCLI().exec_file("cml-colab-l4-abc", str(script), exec_timeout=140, os_timeout=175)
    assert killed["pid"] == 4321
    assert proc.communicate_timeouts[0] == 175


def test_exec_rejects_inverted_timeouts(tmp_path: Path) -> None:
    script = tmp_path / "hb.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="os_timeout"):
        ColabCLI().exec_file("sess", str(script), exec_timeout=140, os_timeout=140)


def test_tpu_tier_helpers_and_provisioning(monkeypatch: pytest.MonkeyPatch) -> None:
    from clearml_colab_autoscaler.colab_cli import ColabSession, is_tpu_tier

    assert is_tpu_tier("V5E1")
    assert is_tpu_tier("v6e1")
    assert not is_tpu_tier("L4")
    assert not is_tpu_tier(None)

    seen: dict[str, object] = {}

    def popen(cmd, **kwargs):  # type: ignore[no-untyped-def]
        seen["cmd"] = cmd
        return FakeProc(stdout="ready", code=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    ColabCLI().create_session("cml-colab-v5e1-abc123", "V5E1", high_mem=True)
    assert seen["cmd"] == [
        "colab",
        "--auth=adc",
        "new",
        "-s",
        "cml-colab-v5e1-abc123",
        "--tpu",
        "V5E1",
    ]
    ColabCLI().create_session("cml-colab-l4-abc123", "L4", high_mem=False)
    gpu_cmd = seen["cmd"]
    assert "--gpu" in gpu_cmd and "L4" in gpu_cmd
    assert "--tpu" not in gpu_cmd and "--high-mem" not in gpu_cmd

    assert ColabSession("s", "ep", "L4", "standard", "TPU").is_tpu
    assert ColabSession("s", "ep", "V5E1", "standard", "GPU").is_tpu
    assert not ColabSession("s", "ep", "L4", "standard", "GPU").is_tpu


def test_unassign_endpoint_uses_sibling_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = tmp_path / "venv" / "bin"
    tools.mkdir(parents=True)
    executable = tools / "colab"
    executable.write_text("tool", encoding="utf-8")
    python = tools / "python"
    python.write_text("python", encoding="utf-8")
    link = tmp_path / "bin" / "colab"
    link.parent.mkdir()
    link.symlink_to(executable)
    seen: dict[str, object] = {}
    proc = FakeProc(code=0)

    def popen(cmd: list[str], **kwargs: object) -> FakeProc:
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    result = ColabCLI(colab_bin=str(link)).unassign_endpoint("ep.safe-1")
    assert result.returncode == 0
    command = seen["cmd"]
    assert command[0] == str(python)
    assert command[1:3] == ["-c", command[2]]
    assert "state.client.unassign(sys.argv[2])" in command[2]
    assert command[-3:] == ["adc", "ep.safe-1", ""]  # no --config for default store
    assert seen["kwargs"]["start_new_session"] is True
    assert proc.communicate_timeouts == [DEFAULT_STOP_TIMEOUT]


def test_unassign_endpoint_rejects_unsafe_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        ColabCLI(colab_bin=str(tmp_path / "missing")).unassign_endpoint("ep;bad")


def test_create_session_injects_default_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COLAB_CLI_REQUEST_TIMEOUT", raising=False)
    seen: dict[str, object] = {}

    def popen(cmd: list[str], **kwargs: object) -> FakeProc:
        seen["env"] = kwargs["env"]
        return FakeProc(stdout="ready", code=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    ColabCLI(create_request_timeout=300).create_session("cml-colab-v5e1-a1", "V5E1")
    assert seen["env"]["COLAB_CLI_REQUEST_TIMEOUT"] == "300"


def test_create_session_preserves_explicit_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLAB_CLI_REQUEST_TIMEOUT", "777")
    seen: dict[str, object] = {}

    def popen(cmd: list[str], **kwargs: object) -> FakeProc:
        seen["env"] = kwargs["env"]
        return FakeProc(stdout="ready", code=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    ColabCLI().create_session("cml-colab-l4-a1", "L4")
    assert seen["env"]["COLAB_CLI_REQUEST_TIMEOUT"] == "777"


def test_create_request_timeout_is_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProc(stderr="Allocation request for V5E1 timed out", code=1)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabAllocationError, match="timed out"):
        ColabCLI().create_session("cml-colab-v5e1-a1", "V5E1")


def test_cli_routes_credentials_and_config_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COLAB_CLI_REQUEST_TIMEOUT", raising=False)
    seen: dict[str, object] = {}

    def popen(cmd: list[str], **kwargs: object) -> FakeProc:
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        return FakeProc(stdout="[s1] ep1 | Hardware: L4 | Shape: standard | Variant: GPU\n")

    monkeypatch.setattr(subprocess, "Popen", popen)
    store = tmp_path / "accounts" / "second" / "sessions.json"
    cli = ColabCLI(
        account_name="second",
        credentials_file="/etc/colab/second/adc.json",
        config_path=str(store),
    )
    sessions = cli.list_sessions()
    assert seen["cmd"][:4] == ["colab", "--config", str(store), "--auth=adc"]
    assert store.parent.is_dir()
    env = seen["env"]
    assert env["GOOGLE_APPLICATION_CREDENTIALS"] == "/etc/colab/second/adc.json"
    assert "COLAB_CLI_ASSIGN_RETRIES" not in env
    assert [session.account for session in sessions] == ["second"]

    # Legacy constructor: no --config, no credential override.
    legacy = ColabCLI()
    legacy.list_sessions()
    assert seen["cmd"][:2] == ["colab", "--auth=adc"]  # type: ignore[index]
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in seen["env"]  # type: ignore[operator]


def test_unassign_endpoint_authenticates_as_owning_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = tmp_path / "venv" / "bin"
    tools.mkdir(parents=True)
    (tools / "colab").write_text("tool", encoding="utf-8")
    (tools / "python").write_text("python", encoding="utf-8")
    link = tmp_path / "colab"
    link.symlink_to(tools / "colab")
    seen: dict[str, object] = {}

    def popen(cmd: list[str], **kwargs: object) -> FakeProc:
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        return FakeProc(code=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    store = str(tmp_path / "accounts" / "second" / "sessions.json")
    ColabCLI(
        colab_bin=str(link),
        account_name="second",
        credentials_file="/etc/colab/second/adc.json",
        config_path=store,
    ).unassign_endpoint("ep-1")
    command = seen["cmd"]
    assert command[0] == str(tools / "python")  # type: ignore[index]
    assert command[-3:] == ["adc", "ep-1", store]  # type: ignore[index]
    assert "state.config_path = sys.argv[3] if sys.argv[3] else state.config_path" in str(
        command[2]
    )
    env = seen["env"]
    assert env["GOOGLE_APPLICATION_CREDENTIALS"] == "/etc/colab/second/adc.json"  # type: ignore[index]


# Output captured from google-colab-cli 0.8.x. Its daily auto-update check
# prepends a multi-line banner to stdout of `sessions` and `usage`; the parsers
# must keep working across such banners.
UPDATE_BANNER = (
    "\n"
    "[colab] A new version of Colab CLI is available: 0.9.0 (current: 0.8.0)\n"
    "[colab] You can run 'colab update --install' to upgrade in place.\n"
    "[colab] Run 'uv tool upgrade google-colab-cli' to update.\n"
    '[colab] To silence this check, set "enable_update_check": false in '
    "~/.config/colab-cli/settings.json\n"
    "\n"
)
SESSIONS_08X = (
    "[cml-colab-l4-a1b2c3] ep-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
    "[manual-l4] ep-999 | Hardware: L4 | Shape: High-RAM | Variant: GPU\n"
    "[cml-colab-v5e1-d4e5f6] ep-tpu1 | Hardware: V5E1 | Shape: Standard | Variant: TPU\n"
    "[?] ep-orphan | Hardware: T4 | Shape: Standard | Variant: GPU\n"
    "[cml-colab-g4-a7b8c9] ep-g4 | Hardware: G4 | Shape: Standard | Variant: GPU"
    " | Status: Idle\n"
)
USAGE_08X = "Current balance: 87.53 compute units\nUsage rate: 4.66/hr\nActive assignments: 2\n"


def test_sessions_parser_handles_google_colab_cli_0_8_output() -> None:
    sessions = parse_sessions(UPDATE_BANNER + SESSIONS_08X)
    assert [(s.name, s.endpoint_id, s.hardware, s.shape, s.variant) for s in sessions] == [
        ("cml-colab-l4-a1b2c3", "ep-abc123", "L4", "Standard", "GPU"),
        ("manual-l4", "ep-999", "L4", "High-RAM", "GPU"),
        ("cml-colab-v5e1-d4e5f6", "ep-tpu1", "V5E1", "Standard", "TPU"),
        ("?", "ep-orphan", "T4", "Standard", "GPU"),
        ("cml-colab-g4-a7b8c9", "ep-g4", "G4", "Standard", "GPU"),
    ]
    assert sessions[2].is_tpu
    assert not sessions[1].is_tpu
    # An unnamed orphan is never mistaken for a managed session.
    assert not sessions[3].name.startswith("cml-colab-")


def test_usage_parser_handles_google_colab_cli_0_8_output() -> None:
    assert parse_usage(UPDATE_BANNER + USAGE_08X) == ColabUsage(
        balance=87.53, usage_rate=4.66, active_assignments=2
    )
    zero = "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
    assert parse_usage(zero) == ColabUsage(0.0, 0.0, 0)


def test_list_sessions_and_usage_survive_update_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(stdout=UPDATE_BANNER + SESSIONS_08X, code=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    sessions = ColabCLI(account_name="second").list_sessions()
    assert [session.account for session in sessions] == ["second"] * 5
    proc = FakeProc(stdout=UPDATE_BANNER + USAGE_08X, code=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    assert ColabCLI().get_usage().balance == 87.53


def test_empty_fleet_banner_from_0_8_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    banner = (
        "[colab] A new version of Colab CLI is available: 0.9.0 (current: 0.8.0)\n"
        "[colab] Run 'uv tool upgrade google-colab-cli' to update.\n"
        "\n"
        "[colab] No active sessions found on server.\n"
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: FakeProc(stdout=banner))
    assert ColabCLI().list_sessions() == []


def test_cli_0_8_command_line_and_error_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def popen(cmd: list[str], **kwargs: object) -> FakeProc:
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        return FakeProc(stdout="ready", code=0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    cli = ColabCLI(config_path="/tmp/stores/second/sessions.json")
    cli.create_session("cml-colab-v5e1-a1b2c3", "V5E1")
    cmd = seen["cmd"]
    assert cmd[0] == "colab"
    assert cmd[1:3] == ["--config", "/tmp/stores/second/sessions.json"]  # session state file
    assert cmd[3] == "--auth=adc"
    assert cmd[4:] == ["new", "-s", "cml-colab-v5e1-a1b2c3", "--tpu", "V5E1"]
    env = seen["env"]
    assert env["COLAB_CLI_ASSIGN_RETRIES"] == "0"  # type: ignore[index]
    assert env["COLAB_CLI_REQUEST_TIMEOUT"] == "300"  # type: ignore[index]

    # 0.8.x raises for an unsupported accelerator; that is a command error,
    # not a capacity failure, so no fallback tier is tried.
    proc = FakeProc(
        stderr="Invalid value for '--gpu': unsupported value 'K80'."
        " Supported: T4, L4, G4, H100, A100.",
        code=2,
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: proc)
    with pytest.raises(ColabCommandError, match="unsupported value"):
        ColabCLI().create_session("cml-colab-k80-a1b2c3", "K80")


def test_unassign_script_matches_colab_cli_0_8_state_module() -> None:
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(ColabCLI.unassign_endpoint))
    command = next(
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "state.client.unassign" in node.value
    )
    # google-colab-cli 0.8.x keeps the singleton in colab_cli.common and the
    # session state file plus auth strategy on it as plain attributes.
    assert "from colab_cli.common import state" in command
    assert "state.auth_provider = sys.argv[1]" in command
    assert "state.config_path = sys.argv[3]" in command
    assert command.rstrip().endswith("state.client.unassign(sys.argv[2])")


def test_dockerfile_pins_google_colab_cli_to_the_tested_line() -> None:
    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()
    assert 'uv tool install "google-colab-cli>=0.8.0,<0.9.0"' in dockerfile
