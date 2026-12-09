"""Shared fixtures. A real `colab` binary is never executed from this suite."""

from __future__ import annotations

import subprocess

import pytest

_REAL_POPEN = subprocess.Popen


class _GuardedPopen(_REAL_POPEN):
    def __init__(self, args, *popen_args, **kwargs):  # type: ignore[no-untyped-def]
        cmd = args if isinstance(args, (list, tuple)) else [args]
        executable = str(cmd[0]) if cmd else ""
        if executable == "colab" or executable.endswith("/colab"):
            raise RuntimeError("refusing to execute the real colab binary during tests")
        super().__init__(args, *popen_args, **kwargs)


@pytest.fixture(autouse=True)
def _block_real_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "Popen", _GuardedPopen)


@pytest.fixture(autouse=True)
def _clear_secrets() -> None:
    from clearml_colab_autoscaler.redact import clear_registered_secrets

    clear_registered_secrets()
    yield
    clear_registered_secrets()


class NS:
    """Plain attribute bag. MagicMock would invent missing fields."""

    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


class Clock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.t = now

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds
