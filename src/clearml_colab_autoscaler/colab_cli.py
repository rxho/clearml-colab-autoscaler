"""Mockable wrapper around the ``colab`` binary.

This is the only module that invokes ``colab``. ``create_session`` never applies
a short kill timeout: a killed ``POST /tun/m/assign`` can leave an invisible
billing orphan. Listing, stopping, and exec have explicit timeouts, and a
non-zero ``colab sessions`` is a transient error — never "zero sessions".
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import threading
from dataclasses import dataclass, replace
from pathlib import Path

from .redact import redact

DEFAULT_LIST_TIMEOUT = 30.0
DEFAULT_STOP_TIMEOUT = 60.0
DEFAULT_CREATE_REQUEST_TIMEOUT = 300.0
_SAFE_ENDPOINT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_SESSION_RE_PARTS = (
    r"^\[(?P<name>[^\]]+)\]\s+",
    r"(?P<endpoint>\S+)\s+\|\s+",
    r"Hardware:\s*(?P<hardware>.*?)\s+\|\s+",
    r"Shape:\s*(?P<shape>.*?)\s+\|\s+",
    r"Variant:\s*(?P<variant>\S+)",
    r"(?:\s+\|\s+Status:\s*(?P<status>.*?))?\s*$",
)
SESSION_LINE_RE = re.compile("".join(_SESSION_RE_PARTS))


def _resolve_colab_python(colab_bin: str) -> str:
    path = shutil.which(colab_bin)
    if path is None and Path(colab_bin).exists():
        path = colab_bin
    if path is None:
        raise ColabCommandError(f"cannot resolve colab executable: {colab_bin}")
    resolved = Path(path).resolve()
    sibling = resolved.parent / "python"
    if sibling.is_file():
        return str(sibling)
    try:
        first_line = resolved.read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        first_line = ""
    if first_line.startswith("#!"):
        interpreter = first_line[2:].strip().split(maxsplit=1)[0]
        if Path(interpreter).is_file():
            return interpreter
    raise ColabCommandError(f"cannot resolve Python interpreter beside {resolved}")


_ALLOCATION_MARKERS = (
    "503",
    "502",
    "504",
    "412",
    "429",
    "TooManyAssignmentsError",
    "Allocation refused",
    "QUOTA_DENIED",
    "DENYLISTED",
    "UNAVAILABLE",
    "ReadTimeout",
    "timed out",
)
_TRANSIENT_MARKERS = (
    "SSLEOFError",
    "SSLError",
    "ConnectionError",
    "Max retries exceeded",
    "RemoteDisconnected",
)
_ERROR_SUMMARY_LIMIT = 400


class ColabError(RuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(redact(message))


class ColabTransientError(ColabError):
    """``colab sessions`` failed. Callers must not treat this as an empty fleet."""


class ColabAllocationError(ColabError):
    """Capacity or 503 failure from ``colab new``. Safe to try the next GPU tier."""


class ColabCommandError(ColabError):
    """A colab command failed for a reason other than capacity."""


class ColabTimeoutError(ColabError):
    """The local process group was killed after ``os_timeout``."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


TPU_TIERS: frozenset[str] = frozenset({"V5E1", "V6E1"})


def is_tpu_tier(tier: str | None) -> bool:
    return bool(tier and str(tier).strip().upper() in TPU_TIERS)


@dataclass(frozen=True)
class ColabSession:
    name: str
    endpoint_id: str
    hardware: str
    shape: str
    variant: str
    account: str = "default"

    @property
    def is_tpu(self) -> bool:
        return self.variant.strip().upper() == "TPU" or is_tpu_tier(self.hardware)


@dataclass(frozen=True)
class ColabUsage:
    balance: float
    usage_rate: float
    active_assignments: int


def parse_sessions(text: str) -> list[ColabSession]:
    """Parse ``colab sessions`` output, ignoring banners and blank lines."""
    sessions: list[ColabSession] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[colab]"):
            continue
        match = SESSION_LINE_RE.match(line)
        if not match:
            continue
        sessions.append(
            ColabSession(
                name=match.group("name"),
                endpoint_id=match.group("endpoint"),
                hardware=match.group("hardware").strip(),
                shape=match.group("shape").strip(),
                variant=match.group("variant").strip(),
            )
        )
    return sessions


_USAGE_BALANCE_RE = re.compile(
    r"current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)\s+compute\s+units",
    re.IGNORECASE,
)
_USAGE_RATE_RE = re.compile(r"usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.IGNORECASE)
_USAGE_ASSIGNMENTS_RE = re.compile(r"active\s+assignments:\s*([0-9]+)", re.IGNORECASE)


def parse_usage(stdout: str) -> ColabUsage:
    """Parse ``colab usage`` output; a missing field is transient, never zero."""
    balance = _USAGE_BALANCE_RE.search(stdout)
    rate = _USAGE_RATE_RE.search(stdout)
    assignments = _USAGE_ASSIGNMENTS_RE.search(stdout)
    found = (("balance", balance), ("usage rate", rate), ("assignments", assignments))
    if balance is None or rate is None or assignments is None:
        missing = [name for name, match in found if match is None]
        raise ColabTransientError(f"colab usage output missing {', '.join(missing)}")
    return ColabUsage(
        balance=float(balance.group(1)),
        usage_rate=float(rate.group(1)),
        active_assignments=int(assignments.group(1)),
    )


def _is_allocation_failure(text: str) -> bool:
    return any(marker in text for marker in _ALLOCATION_MARKERS)


def _is_transient_network(text: str) -> bool:
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def _summarize_error(text: str) -> str:
    """Keep the exception tail when a Rich traceback would flood the log."""
    cleaned = (text or "").strip()
    if len(cleaned) <= _ERROR_SUMMARY_LIMIT:
        return cleaned
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    tail = "\n".join(lines[-6:])
    if len(tail) > _ERROR_SUMMARY_LIMIT:
        tail = tail[-_ERROR_SUMMARY_LIMIT:]
    return tail


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


class ColabCLI:
    """Subprocess facade. Tests inject a fake; production uses ``colab --auth=adc``."""

    def __init__(
        self,
        colab_bin: str = "colab",
        auth_mode: str = "adc",
        create_request_timeout: float = DEFAULT_CREATE_REQUEST_TIMEOUT,
        account_name: str = "default",
        credentials_file: str | None = None,
        config_path: str | None = None,
    ) -> None:
        self.colab_bin = colab_bin
        self.auth_mode = auth_mode
        self.create_request_timeout = create_request_timeout
        self.account_name = account_name
        self.credentials_file = credentials_file or None
        self.config_path = config_path or None
        self._active: dict[str, subprocess.Popen[str]] = {}
        self._lock = threading.Lock()

    def list_sessions(self, timeout: float = DEFAULT_LIST_TIMEOUT) -> list[ColabSession]:
        try:
            result = self._run(["sessions"], timeout=timeout)
        except ColabTimeoutError as exc:
            raise ColabTransientError(str(exc)) from exc
        if result.returncode != 0:
            detail = _summarize_error(result.stderr or result.stdout or "colab sessions failed")
            raise ColabTransientError(detail)
        return [
            replace(session, account=self.account_name) for session in parse_sessions(result.stdout)
        ]

    def get_usage(self, timeout: float = DEFAULT_LIST_TIMEOUT) -> ColabUsage:
        """Current compute-unit balance and burn rate. Failures are transient."""
        try:
            result = self._run(["usage"], timeout=timeout)
        except ColabTimeoutError as exc:
            raise ColabTransientError(str(exc)) from exc
        if result.returncode != 0:
            detail = _summarize_error(result.stderr or result.stdout or "colab usage failed")
            raise ColabTransientError(detail)
        return parse_usage(result.stdout)

    def create_session(self, name: str, tier: str, *, high_mem: bool = False) -> CommandResult:
        """Allocate a runtime. There is intentionally no kill timeout.

        ``COLAB_CLI_ASSIGN_RETRIES=0`` makes 503 / TooManyAssignmentsError return
        immediately instead of retrying inside the CLI. TPU tiers provision with
        ``--tpu`` and never take ``--high-mem``.
        """
        if is_tpu_tier(tier):
            args = ["new", "-s", name, "--tpu", tier]
        else:
            args = ["new", "-s", name, "--gpu", tier]
            if high_mem:
                args.append("--high-mem")
        extra_env = {"COLAB_CLI_ASSIGN_RETRIES": "0"}
        if not os.environ.get("COLAB_CLI_REQUEST_TIMEOUT") and self.create_request_timeout > 0:
            value = float(self.create_request_timeout)
            extra_env["COLAB_CLI_REQUEST_TIMEOUT"] = str(
                int(value) if value.is_integer() else value
            )
        result = self._run(
            args,
            timeout=None,
            extra_env=extra_env,
        )
        if result.returncode != 0:
            blob = f"{result.stdout}\n{result.stderr}"
            summary = _summarize_error(blob)
            if _is_allocation_failure(blob):
                raise ColabAllocationError(summary)
            if _is_transient_network(blob):
                raise ColabTransientError(summary or "colab new failed")
            raise ColabCommandError(summary or "colab new failed")
        return result

    def unassign_endpoint(
        self,
        endpoint_id: str,
        timeout: float = DEFAULT_STOP_TIMEOUT,
    ) -> CommandResult:
        if not _SAFE_ENDPOINT_RE.fullmatch(endpoint_id):
            raise ValueError("endpoint_id contains unsafe characters")
        colab_python = _resolve_colab_python(self.colab_bin)
        command = (
            "import sys; from colab_cli.common import state; "
            "state.auth_provider = sys.argv[1]; "
            "state.config_path = sys.argv[3] if sys.argv[3] else state.config_path; "
            "state.client.unassign(sys.argv[2])"
        )
        proc = subprocess.Popen(
            [colab_python, "-c", command, self.auth_mode, endpoint_id, self.config_path or ""],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self._base_env(),
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_process_group(proc)
            stdout, stderr = proc.communicate()
            raise ColabTimeoutError(
                f"colab unassign exceeded os timeout {timeout}s: {redact(stderr or stdout or '')}"
            ) from exc
        result = CommandResult(proc.returncode or 0, stdout or "", stderr or "")
        if result.returncode != 0:
            raise ColabCommandError(_summarize_error(result.stderr or result.stdout))
        return result

    def stop_session(self, name: str, timeout: float = DEFAULT_STOP_TIMEOUT) -> CommandResult:
        result = self._run(["stop", "-s", name], timeout=timeout)
        if result.returncode != 0:
            detail = _summarize_error(result.stderr or result.stdout or "colab stop failed")
            raise ColabCommandError(detail)
        return result

    def exec_file(
        self,
        session: str,
        script_path: str,
        *,
        exec_timeout: float,
        os_timeout: float,
    ) -> CommandResult:
        """Run a local file on the remote kernel.

        ``os_timeout`` is the local process-group kill. It must be strictly
        greater than the remote ``--timeout`` so a half-open WebSocket cannot
        outlive the call.
        """
        if not os_timeout > exec_timeout > 0:
            raise ValueError(
                "exec timeout invariant violated: "
                f"os_timeout ({os_timeout}) > exec_timeout ({exec_timeout}) > 0"
            )
        args = [
            "exec",
            "-s",
            session,
            "--timeout",
            str(int(exec_timeout) if float(exec_timeout).is_integer() else exec_timeout),
            "-f",
            script_path,
        ]
        result = self._run(args, timeout=os_timeout, cancel_key=f"exec:{session}")
        if result.returncode != 0:
            detail = _summarize_error(result.stderr or result.stdout or "colab exec failed")
            raise ColabCommandError(detail)
        return result

    def cancel(self, key: str) -> None:
        """Kill a local in-flight command. Does not stop the remote Colab session."""
        with self._lock:
            proc = self._active.get(key)
        if proc is not None and proc.poll() is None:
            _kill_process_group(proc)

    def _base_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.pop("COLAB_CLI_ASSIGN_RETRIES", None)
        if self.credentials_file:
            env["GOOGLE_APPLICATION_CREDENTIALS"] = self.credentials_file
        return env

    def _run(
        self,
        args: list[str],
        *,
        timeout: float | None,
        extra_env: dict[str, str] | None = None,
        cancel_key: str | None = None,
    ) -> CommandResult:
        cmd = [self.colab_bin]
        if self.config_path:
            Path(self.config_path).parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--config", self.config_path])
        cmd.extend([f"--auth={self.auth_mode}", *args])
        env = self._base_env()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        if cancel_key:
            with self._lock:
                self._active[cancel_key] = proc
        try:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                _kill_process_group(proc)
                stdout, stderr = proc.communicate()
                raise ColabTimeoutError(
                    f"colab {' '.join(args)} exceeded os timeout {timeout}s: {stderr or stdout}"
                ) from exc
            return CommandResult(
                returncode=proc.returncode if proc.returncode is not None else 1,
                stdout=stdout or "",
                stderr=stderr or "",
            )
        finally:
            if cancel_key:
                with self._lock:
                    self._active.pop(cancel_key, None)
