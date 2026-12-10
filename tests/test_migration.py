from __future__ import annotations

import signal
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from clearml_colab_autoscaler import MigrationHelper
from clearml_colab_autoscaler.migration import _load_task


class NS:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


def test_signal_sets_stop_and_restores_handler() -> None:
    previous = signal.getsignal(signal.SIGTERM)
    helper = MigrationHelper(NS())
    helper.install_signal_handlers()
    try:
        assert helper.should_stop() is False
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert helper.should_stop() is True
    finally:
        helper.close()
    assert signal.getsignal(signal.SIGTERM) == previous


def test_parent_chain_returns_nearest_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    artifact = NS(get_local_copy=lambda *_args, **_kwargs: str(checkpoint))
    parent = NS(id="parent-1", parent=None, artifacts={"latest_checkpoint": artifact})
    child = NS(id="child", parent="parent-1")
    monkeypatch.setattr("clearml_colab_autoscaler.migration._load_task", lambda task_id: parent)
    helper = MigrationHelper(child)
    path, generation = helper.load_parent_checkpoint()
    assert path == checkpoint
    assert generation == 1
    assert helper.derive_seed(7) == helper.derive_seed(7)
    assert helper.derive_seed(7) != 7


def test_parent_cycle_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "clearml_colab_autoscaler.migration._load_task",
        lambda task_id: NS(id=task_id, parent="loop", artifacts={}),
    )
    helper = MigrationHelper(NS(id="loop", parent="loop"))
    assert helper.load_parent_checkpoint() == (None, 0)


def test_local_copy_does_not_extract_and_copies_destination(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    downloaded = tmp_path / "downloaded.pt"
    downloaded.write_bytes(b"weights")
    calls: list[dict[str, object]] = []

    def get_local_copy(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(downloaded)

    artifact = NS(get_local_copy=get_local_copy)
    parent = NS(id="parent-1", parent=None, artifacts={"latest_checkpoint": artifact})
    helper = MigrationHelper(NS(id="child", parent="parent-1"))
    dest = tmp_path / "nested" / "weights.pt"
    monkeypatch.setattr(
        "clearml_colab_autoscaler.migration._load_task",
        lambda _task_id: parent,
    )
    path, generation = helper.load_parent_checkpoint(dest)
    assert generation == 1
    assert path == dest
    assert dest.read_bytes() == b"weights"
    assert calls == [{"extract_archive": False, "raise_on_error": True}]


def test_missing_local_copy_is_not_a_path_named_none(monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = NS(get_local_copy=lambda **_kwargs: None)
    parent = NS(id="parent-1", parent=None, artifacts={"latest_checkpoint": artifact})
    monkeypatch.setattr("clearml_colab_autoscaler.migration._load_task", lambda _task_id: parent)
    helper = MigrationHelper(NS(id="child", parent="parent-1"))
    assert helper.load_parent_checkpoint() == (None, 0)


def test_upload_rejects_empty_file_and_waits(tmp_path: Path) -> None:
    empty = tmp_path / "empty.pt"
    empty.write_bytes(b"")
    task = MagicMock()
    helper = MigrationHelper(task)
    with pytest.raises(ValueError, match="empty"):
        helper.upload_checkpoint(empty)
    task.upload_artifact.assert_not_called()
    ready = tmp_path / "ready.pt"
    ready.write_bytes(b"ok")
    helper.upload_checkpoint(ready)
    task.upload_artifact.assert_called_once_with(
        name="latest_checkpoint",
        artifact_object=str(ready),
        wait_on_upload=True,
    )
    task.upload_artifact.return_value = False
    with pytest.raises(RuntimeError, match="did not finish"):
        helper.upload_checkpoint(ready)


def test_load_task_uses_clearml_id(monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, str] = {}

    class FakeTask:
        @staticmethod
        def get_task(task_id: str) -> str:
            called["task_id"] = task_id
            return task_id

    monkeypatch.setattr("clearml.Task", FakeTask)
    assert _load_task("abc") == "abc"
    assert called["task_id"] == "abc"


class AbortTask:
    """Minimal task double that records abort-callback registrations."""

    def __init__(self, calls: list[object]) -> None:
        self.calls = calls
        self.register_kwargs: dict[str, object] = {}

    def register_abort_callback(self, callback: object, **kwargs: object) -> None:
        self.calls.append(callback)
        self.register_kwargs = dict(kwargs)

    def upload_artifact(self, **_kwargs: object) -> bool:
        return True


def _wait_until_stop(helper: MigrationHelper) -> None:
    deadline = time.monotonic() + 2
    while not helper.should_stop() and time.monotonic() < deadline:
        time.sleep(0.01)


def test_migration_helper_registers_abort_callback_and_waits_for_final_upload(
    tmp_path: Path,
) -> None:
    calls: list[object] = []
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    task = AbortTask(calls)
    helper = MigrationHelper(task)
    helper.install_signal_handlers()
    try:
        assert helper._abort_registered is True
        assert calls == [helper._on_abort]
        assert task.register_kwargs == {"callback_execution_timeout": 180.0}

        helper.upload_checkpoint(checkpoint)
        assert helper._checkpoint_done.is_set() is False

        thread = threading.Thread(target=helper._on_abort)
        thread.start()
        _wait_until_stop(helper)
        assert helper.should_stop() is True
        assert helper._checkpoint_done.is_set() is False
        assert thread.is_alive()

        helper.upload_checkpoint(checkpoint)
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert helper._checkpoint_done.is_set() is True
    finally:
        helper.close()


def test_migration_helper_close_unblocks_abort_and_unregisters_on_normal_exit() -> None:
    calls: list[object] = []
    with pytest.raises(ValueError, match="abort_timeout_seconds"):
        MigrationHelper(AbortTask(calls), abort_timeout_seconds=0)

    blocking = MigrationHelper(AbortTask(calls))
    blocking.install_signal_handlers()
    assert blocking.abort_timeout_seconds == 180.0
    thread = threading.Thread(target=blocking._on_abort)
    thread.start()
    _wait_until_stop(blocking)
    assert thread.is_alive()
    blocking.close()
    thread.join(timeout=5)
    assert not thread.is_alive()
    # A delivered abort must not unregister: the agent still owns the task.
    assert calls == [blocking._on_abort]

    calls.clear()
    with MigrationHelper(AbortTask(calls)) as clean:
        assert clean._abort_registered is True
    assert calls[-1] is None
    assert clean._abort_registered is False
    assert clean._checkpoint_done.is_set() is True
