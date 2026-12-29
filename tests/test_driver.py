from __future__ import annotations

import threading
from dataclasses import replace as dataclasses_replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from clearml.automation.auto_scaler import WorkerId
from clearml.automation.cloud_driver import CloudDriver

from clearml_colab_autoscaler.colab_cli import (
    ColabAllocationError,
    ColabCommandError,
    ColabSession,
    ColabTransientError,
    CommandResult,
)
from clearml_colab_autoscaler.config import ColabAccountConfig
from clearml_colab_autoscaler.driver import (
    ColabDriver,
    _daemon_launch,
    _prefetch_daemon_launch,
    render_bootstrap_script,
)

QUEUES = ["colab-p0", "colab-p1", "colab-p2"]


def assert_config_file_before_daemon(script: str) -> None:
    command = "clearml-agent --config-file /root/clearml.conf daemon"
    assert command in script
    assert script.index("--config-file /root/clearml.conf") < script.index(" daemon ")


def make_driver(**overrides: object) -> ColabDriver:
    cli = overrides.pop("cli", MagicMock())
    keepalive = overrides.pop("keepalive_manager", MagicMock())
    values: dict[str, object] = {
        "git_user": "git-user",
        "git_pass": "git-password-value",
        "extra_clearml_conf": "agent.extra: true",
        "api_server": "http://apiserver:8008",
        "web_server": "http://webserver:8080",
        "files_server": "http://fileserver:8081",
        "access_key": "access-key",
        "secret_key": "super-secret-value",
        "auth_token": "",
        "extra_vm_bash_script": "echo bootstrap-extra",
        "docker_image": "",
        "worker_api_server": "https://clearml-api.example",
        "worker_web_server": "https://clearml.example",
        "worker_files_server": "https://clearml-files.example",
        "cli": cli,
        "keepalive_manager": keepalive,
    }
    values.update(overrides)
    return ColabDriver(**values)


def _capture_exec(cli: MagicMock) -> list[str]:
    scripts: list[str] = []

    def exec_file(session: str, path: str, **kwargs: object) -> CommandResult:
        scripts.append(Path(path).read_text(encoding="utf-8"))
        return CommandResult(0, "ok", "")

    cli.exec_file.side_effect = exec_file
    return scripts


def test_driver_is_cloud_driver_and_implements_abstract_api() -> None:
    driver = make_driver()
    assert isinstance(driver, CloudDriver)
    assert driver.kind() == "Colab"
    assert driver.instance_type_key() == "gpu_tier"
    assert driver.instance_id_command() == 'echo "${COLAB_SESSION_NAME:-unknown}"'


def test_from_config_does_not_open_a_clearml_session(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("Session() must not be constructed when hosts are explicit")

    monkeypatch.setattr("clearml.backend_api.session.Session", boom)
    driver = ColabDriver.from_config(
        {
            "hyper_params": {
                "git_user": "git-user",
                "git_pass": "git-password-value",
                "default_docker_image": "",
                "tags": "",
                "workers_prefix": "cml-colab",
            },
            "configurations": {
                "extra_clearml_conf": "",
                "extra_vm_bash_script": "",
            },
            "api_server": "http://apiserver:8008",
            "web_server": "http://webserver:8080",
            "files_server": "http://fileserver:8081",
            "worker_api_server": "https://clearml-api.example",
            "access_key": "access-key",
            "secret_key": "super-secret-value",
            "session_prefix": "cml-colab-",
            "tier_limits": {"L4": 2},
            "max_account_gpu": None,
            "max_account_tpu": 1,
        }
    )
    assert isinstance(driver, CloudDriver)
    assert driver.kind() == "Colab"
    assert driver.worker_api_server == "https://clearml-api.example"
    assert driver.workers_prefix == "cml-colab"
    assert driver.tier_limits == {"L4": 2}
    assert driver.max_account_gpu is None
    assert driver.max_account_tpu == 1


def test_worker_id_matches_clearml_regex() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = []
    cli.create_session.return_value = CommandResult(0, "ready", "")
    scripts = _capture_exec(cli)
    session_name = driver.spin_up_worker(
        resource={"queues": QUEUES, "tier_fallback": ["L4"]},
        worker_prefix="cml-colab",
        queue_name="colab-p0",
        task_id="",
    )
    assert session_name is not None
    assert ":" not in session_name
    assert "/" not in session_name
    assert session_name.startswith("cml-colab-l4-")
    worker_id = driver.last_metadata["worker_id"]
    parsed = WorkerId(worker_id)
    assert parsed.prefix == "cml-colab"
    assert parsed.name == "gpu"
    assert parsed.instance_type == "L4"
    assert parsed.cloud_id == session_name
    assert worker_id == f"cml-colab:gpu:L4:{session_name}"
    assert scripts


def test_tier_fallback_on_allocation_errors() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = []
    attempted: list[str] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        attempted.append(tier)
        if tier in {"L4", "G4"}:
            raise ColabAllocationError("HTTP 503 TooManyAssignmentsError")
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    _capture_exec(cli)
    session_name = driver.spin_up_worker(
        {"tier_fallback": ["L4", "G4", "T4"], "queues": QUEUES},
        "cml-colab",
        "colab-p0",
        "",
    )
    assert attempted == ["L4", "G4", "T4"]
    assert session_name is not None
    assert "-t4-" in session_name
    assert driver.last_metadata["tier"] == "T4"
    driver.keepalive_manager.start.assert_called_once_with(session_name)


def test_tier_limit_counts_unmanaged_sibling_sessions() -> None:
    driver = make_driver(tier_limits={"L4": 2})
    cli = driver.cli
    cli.list_sessions.return_value = [
        ColabSession("manual-l4", "ep-1", "L4", "standard", "GPU"),
        ColabSession("notebook-l4", "ep-2", "L4", "standard", "GPU"),
    ]
    attempted: list[str] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        attempted.append(tier)
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    _capture_exec(cli)
    session_name = driver.spin_up_worker(
        {"tier_fallback": ["L4", "G4", "T4"], "queues": QUEUES},
        "cml-colab",
        "colab-p0",
        "",
    )
    assert "L4" not in attempted
    assert attempted[0] == "G4"
    assert session_name is not None
    assert session_name.startswith("cml-colab-g4-")
    cli.stop_session.assert_not_called()


def test_prefix_guard_refuses_unmanaged_session() -> None:
    driver = make_driver()
    with pytest.raises(ValueError, match="manual-l4"):
        driver.spin_down_worker("manual-l4")
    driver.cli.stop_session.assert_not_called()
    driver.keepalive_manager.stop.assert_not_called()


def test_bootstrap_failure_stops_orphan() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = []
    cli.create_session.return_value = CommandResult(0, "ready", "")
    cli.exec_file.side_effect = ColabCommandError("bootstrap failed")
    session_name = driver.spin_up_worker(
        {"tier_fallback": ["T4"], "queues": QUEUES},
        "cml-colab",
        "colab-p0",
        "",
    )
    assert session_name is None
    stopped = cli.stop_session.call_args.args[0]
    assert stopped.startswith("cml-colab-")
    driver.keepalive_manager.start.assert_not_called()
    driver.keepalive_manager.stop.assert_called_once_with(stopped)


def test_bootstrap_uses_worker_urls_priority_queues_and_site_packages() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = []
    cli.create_session.return_value = CommandResult(0, "ready", "")
    scripts = _capture_exec(cli)
    driver.spin_up_worker(
        {"tier_fallback": ["L4"], "queues": QUEUES},
        "cml-colab",
        "colab-p0",
        "",
    )
    script = scripts[0]
    compile(script, "bootstrap.py", "exec")
    assert "https://clearml-api.example" in script
    assert "https://clearml.example" in script
    assert "https://clearml-files.example" in script
    assert "http://apiserver:8008" not in script
    assert "agent.package_manager.system_site_packages: true" in script
    assert "--queue colab-p0 colab-p1 colab-p2" in script
    assert_config_file_before_daemon(script)
    assert "COLAB_SESSION_NAME=" in script
    assert "sleep 1" in script
    assert "kill -0" in script
    assert "--foreground" in script
    assert "nohup" in script
    assert "CLEARML_WORKER_ID=" in script
    assert "/content/clearml_agent.log" in script
    assert "/content/clearml_agent.pid" in script
    assert "/content/colab_scaler_meta.json" in script
    assert "sys.executable, '-m', 'pip', 'install'" in script
    assert "--disable-pip-version-check" in script
    assert "clearml-agent" in script
    assert "echo bootstrap-extra" in script
    assert "super-secret-value" not in script or "secret_key" in script
    # The VM conf must contain the secret, but logs must not.
    assert "super-secret-value" in script


def test_high_mem_flag_for_configured_tier() -> None:
    driver = make_driver(high_mem_tiers=["T4"])
    cli = driver.cli
    cli.list_sessions.return_value = []
    seen: dict[str, object] = {}

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        seen["tier"] = tier
        seen["high_mem"] = high_mem
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    _capture_exec(cli)
    driver.spin_up_worker(
        {"tier_fallback": ["T4"], "queues": QUEUES},
        "cml-colab",
        "colab-p0",
        "",
    )
    assert seen == {"tier": "T4", "high_mem": True}


def test_spin_down_retries_verification_once() -> None:
    driver = make_driver()
    session = ColabSession("cml-colab-l4-abc123", "ep", "L4", "standard", "GPU")
    driver.cli.list_sessions.side_effect = [[session], []]
    driver.spin_down_worker("cml-colab-l4-abc123")
    assert driver.cli.stop_session.call_count == 2
    driver.keepalive_manager.stop.assert_called_once_with("cml-colab-l4-abc123")


def test_anonymous_l4_counts_toward_resource_tier_limit_and_is_prefix_guarded() -> None:
    from clearml_colab_autoscaler.colab_cli import parse_sessions

    parsed = parse_sessions("[?] ep-orphan | Hardware: L4 | Shape: Standard | Variant: GPU\n")
    assert parsed[0].name == "?"
    assert parsed[0].hardware == "L4"
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = [
        parsed[0],
        ColabSession("manual-l4", "ep-2", "L4", "standard", "GPU"),
    ]
    attempted: list[str] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        attempted.append(tier)
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    _capture_exec(cli)
    session_name = driver.spin_up_worker(
        {"tier_fallback": ["L4", "G4"], "queues": QUEUES, "tier_limits": {"L4": 2}},
        "cml-colab",
        "colab-p0",
        "",
    )
    assert "L4" not in attempted
    assert session_name is not None and session_name.startswith("cml-colab-g4-")
    with pytest.raises(ValueError, match=r"\?"):
        driver.spin_down_worker("?")
    for call in cli.stop_session.call_args_list:
        assert call.args[0] != "?"


def test_quota_and_timeout_markers_fall_through_tiers() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = []
    attempted: list[str] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        attempted.append(tier)
        if tier == "L4":
            raise RuntimeError("HTTP 412 QUOTA_DENIED")
        if tier == "G4":
            raise RuntimeError("429 UNAVAILABLE ReadTimeout")
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    _capture_exec(cli)
    session_name = driver.spin_up_worker(
        {"tier_fallback": ["L4", "G4", "T4"], "queues": QUEUES},
        "cml-colab",
        "colab-p0",
        "",
    )
    assert attempted == ["L4", "G4", "T4"]
    assert session_name is not None
    assert "-t4-" in session_name


def test_stop_is_verified_only_when_listing_omits_the_session() -> None:
    driver = make_driver()
    session = ColabSession("cml-colab-l4-abc123", "ep", "L4", "standard", "GPU")
    driver.cli.list_sessions.side_effect = ColabTransientError("SSLEOFError")
    driver.spin_down_worker("cml-colab-l4-abc123")
    assert driver.last_stop_verified is False

    driver.cli.list_sessions.side_effect = [[session], [session]]
    driver.spin_down_worker("cml-colab-l4-abc123")
    assert driver.last_stop_verified is False

    driver.cli.list_sessions.side_effect = [[session], []]
    driver.spin_down_worker("cml-colab-l4-abc123")
    assert driver.last_stop_verified is True


def test_spin_down_logs_if_still_listed(caplog: pytest.LogCaptureFixture) -> None:
    driver = make_driver()
    session = ColabSession("cml-colab-l4-abc123", "ep", "L4", "standard", "GPU")
    driver.cli.list_sessions.return_value = [session]
    caplog.set_level("ERROR")
    driver.spin_down_worker("cml-colab-l4-abc123")
    assert driver.cli.stop_session.call_count == 2
    assert "still listed after stop retry" in caplog.text


def test_daemon_queues_follow_the_assigned_tier_not_the_request() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = []
    attempted: list[str] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        attempted.append(tier)
        if tier == "L4":
            raise ColabAllocationError("HTTP 503")
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    scripts = _capture_exec(cli)
    driver.spin_up_worker(
        {
            "tier_fallback": ["L4", "T4"],
            "tier_queues": {
                "L4": ["gpu-mid-p0", "gpu-upgrade"],
                "T4": ["gpu-low-p0", "gpu-low-p1"],
            },
            "queues": ["gpu-mid-p0", "gpu-high-p0"],
        },
        "cml-colab",
        "gpu-mid-p0",
        "",
    )
    assert attempted == ["L4", "T4"]
    script = scripts[0]
    assert "--queue gpu-low-p0 gpu-low-p1" in script
    assert "gpu-mid" not in script
    assert "gpu-upgrade" not in script
    assert "gpu-high" not in script


def test_bootstrap_prefetch_off_by_default_and_on_when_enabled() -> None:
    from clearml_colab_autoscaler.config import ScalerConfig

    off = ColabDriver.from_scaler_config(ScalerConfig())
    assert off.enable_data_prefetch is False
    plain = render_bootstrap_script(
        conf_text="api {}",
        extra_bash="",
        launch_bash=_daemon_launch("w", "s", ["q0"]),
        metadata={},
    )
    assert "clearml-colab-prefetch" not in plain

    enabled = ColabDriver.from_scaler_config(
        ScalerConfig(
            enable_data_prefetch=True,
            data_cache_root="/content/cache",
            data_mount_root="/data",
            data_local_map={"keepme": "/mnt/datasets/keepme"},
            data_local_search_dirs=["/mnt/scratch"],
        )
    )
    script = render_bootstrap_script(
        conf_text="api {}",
        extra_bash="",
        launch_bash=_daemon_launch(
            "w",
            "s",
            ["q0"],
            data_env=enabled._data_env(),
        ),
        metadata={},
        prefetch={
            "package_spec": enabled.data_prefetch_package_spec,
            "install_aria2": True,
            "launch": _prefetch_daemon_launch(
                ["q0"],
                cache_root=enabled.data_cache_root,
                mount_root=enabled.data_mount_root,
                min_free_gb=enabled.data_min_free_gb,
                min_free_pct=enabled.data_min_free_pct,
                max_cache_gb=0.0,
                connections=16,
                poll_interval=15.0,
                lookahead=3,
                use_aria2=True,
                data_env=enabled._data_env(),
            ),
        },
    )
    assert "import clearml_colab_autoscaler" in script
    assert "aria2" in script
    assert "clearml-colab-prefetch" in script
    assert "/content/clearml_prefetch.pid" in script
    # The prefetch daemon is best-effort: its block never exits non-zero.
    prefetch_block = script.split("clearml-colab-prefetch failed to start")[1]
    assert "exit 1" not in prefetch_block
    launch = _daemon_launch("w", "s", ["q0"], data_env=enabled._data_env())
    assert "CLEARML_DATA_CACHE_ROOT=/content/cache" in launch
    assert "CLEARML_DATA_MOUNT_ROOT=/data" in launch
    assert "CLEARML_DATA_LOCAL_MAP=" in launch
    assert "CLEARML_DATA_SEARCH_DIRS=/mnt/scratch" in launch


def test_daemon_launch_without_data_env_matches_legacy_output() -> None:
    launch = _daemon_launch("cml-colab:gpu:L4:s", "s", ["q0", "q1"])
    assert "CLEARML_WORKER_ID=cml-colab:gpu:L4:s" in launch
    assert "clearml-agent --config-file /root/clearml.conf daemon" in launch
    assert "--queue q0 q1 --foreground" in launch


def test_prefetch_daemon_launch_carries_worker_id() -> None:
    launch = _prefetch_daemon_launch(
        ["q0"],
        cache_root="/content/cache",
        mount_root="/data",
        min_free_gb=25.0,
        min_free_pct=15.0,
        max_cache_gb=0.0,
        connections=16,
        poll_interval=15.0,
        lookahead=3,
        use_aria2=True,
        data_env={"CLEARML_DATA_CACHE_ROOT": "/content/cache"},
        worker_id="cml-colab:gpu:L4:s",
    )
    assert "--worker-id cml-colab:gpu:L4:s" in launch
    assert "CLEARML_WORKER_ID=cml-colab:gpu:L4:s" in launch
    assert "CLEARML_DATA_CACHE_ROOT=/content/cache" in launch


def test_prefetch_package_install_is_non_fatal() -> None:
    script = render_bootstrap_script(
        conf_text="api {}",
        extra_bash="",
        launch_bash="true",
        metadata={},
        prefetch={
            "package_spec": "git+https://github.com/rxho/clearml-colab-autoscaler.git",
            "install_aria2": True,
            "launch": "true",
        },
    )
    start = script.index("import clearml_colab_autoscaler'])")
    end = script.index("command -v aria2c")
    package_block = script[start:end]
    # A transient registry failure must not kill the freshly acquired VM.
    assert "check_call" not in package_block
    assert "subprocess.call" in package_block
    assert "warning: prefetch package install failed" in package_block


def test_prefetch_daemon_launch_carries_config_file() -> None:
    from clearml_colab_autoscaler.driver import _prefetch_daemon_launch

    cmd = _prefetch_daemon_launch(
        ["gpu-mid-p0"],
        worker_id="cml-colab:gpu:L4:cml-colab-l4-123456",
        cache_root="/content/clearml_data_cache",
        mount_root="/data",
        min_free_gb=25.0,
        min_free_pct=15.0,
        max_cache_gb=0.0,
        connections=16,
        poll_interval=15.0,
        lookahead=3,
        use_aria2=True,
        data_env={"CLEARML_DATA_CACHE_ROOT": "/content/clearml_data_cache"},
    )
    assert "--config-file /root/clearml.conf" in cmd
    assert "--worker-id cml-colab:gpu:L4:cml-colab-l4-123456" in cmd


def test_build_worker_id_tpu_uses_tpu_resource_name() -> None:
    driver = make_driver()
    assert (
        driver.build_worker_id("cml-colab:gpu", "V5E1", "cml-colab-v5e1-abc123")
        == "cml-colab:tpu:V5E1:cml-colab-v5e1-abc123"
    )
    assert (
        driver.build_worker_id("cml-colab", "V6E1", "cml-colab-v6e1-abc123")
        == "cml-colab:tpu:V6E1:cml-colab-v6e1-abc123"
    )
    assert (
        driver.build_worker_id("cml-colab:gpu", "L4", "cml-colab-l4-abc123")
        == "cml-colab:gpu:L4:cml-colab-l4-abc123"
    )
    assert driver.build_worker_id(
        "cml-colab:gpu", "V5E1", "cml-colab-v5e1-abc123", {"tpu_resource_name": "tpu-9"}
    ).startswith("cml-colab:tpu-9:V5E1:")


def test_spin_up_tpu_provisions_with_tpu_and_cpu_only_agent() -> None:
    driver = make_driver(max_account_tpu=1, tpu_resource_name="tpu")
    cli = driver.cli
    cli.list_sessions.return_value = []
    attempted: list[tuple[str, bool]] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        attempted.append((tier, high_mem))
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    scripts = _capture_exec(cli)
    session = driver.spin_up_worker(
        {
            "tier_fallback": ["V5E1"],
            "queues": ["tpu-p0"],
            "tpu_resource_name": "tpu",
            "max_account_tpu": 1,
            "high_mem_tiers": ["V5E1"],
        },
        "cml-colab:gpu",
        "tpu-p0",
        "",
    )
    assert attempted == [("V5E1", False)]  # --tpu via tier, never --high-mem
    assert session is not None and "-v5e1-" in session
    assert driver.last_metadata["accelerator_type"] == "tpu"
    assert driver.last_metadata["worker_id"].startswith("cml-colab:tpu:V5E1:")
    assert scripts and "--cpu-only" in scripts[0]
    assert "PJRT_DEVICE=TPU" in scripts[0]


def test_spin_up_tpu_respects_account_wide_cap() -> None:
    driver = make_driver(max_account_tpu=1)
    cli = driver.cli
    # Unmanaged sibling TPU sessions count toward the cap.
    cli.list_sessions.return_value = [
        ColabSession("manual-v5e1", "ep-9", "V5E1", "standard", "TPU"),
    ]
    cli.create_session.side_effect = lambda name, tier, high_mem=False: CommandResult(
        0, "ready", ""
    )
    _capture_exec(cli)
    assert (
        driver.spin_up_worker(
            {"tier_fallback": ["V5E1"], "queues": ["tpu-p0"]},
            "cml-colab",
            "tpu-p0",
            "",
        )
        is None
    )
    cli.create_session.assert_not_called()


def test_resolve_queues_for_tier_never_leaks_cross_family_queues() -> None:
    driver = make_driver()
    resource = {
        "queues": ["gpu-q", "tpu-q"],
        "tier_queues": {"V5E1": ["tpu-q"], "L4": ["gpu-q"]},
    }
    assert driver.resolve_queues_for_tier(resource, "V5E1", "tpu-q") == ["tpu-q"]
    # Tier keys are matched case-insensitively.
    assert driver.resolve_queues_for_tier(resource, "l4", "tpu-q") == ["gpu-q"]
    # Without an entry for the tier, the plain queue list is used.
    assert driver.resolve_queues_for_tier(resource, "T4", "gpu-q") == ["gpu-q", "tpu-q"]
    assert driver.resolve_queues_for_tier({"queues": ["gpu-q"]}, "V5E1", "tpu-q") == [
        "gpu-q",
        "tpu-q",
    ]
    assert driver.resolve_queues_for_tier(None, "L4", "gpu-q") == ["gpu-q"]


def test_resolve_queues_for_tier_ignores_other_tier_entries() -> None:
    # Only the entry of the tier being provisioned counts; a GPU entry never
    # widens a TPU worker's queue list.
    driver = make_driver()
    resource = {"tier_queues": {"L4": ["gpu-q"]}}
    assert driver.resolve_queues_for_tier(resource, "V5E1", "tpu-q") == ["tpu-q"]


def test_concurrent_spin_up_metadata_is_thread_safe() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = []
    cli.create_session.return_value = CommandResult(0, "ready", "")
    barrier = threading.Barrier(2)

    def exec_file(session: str, path: str, **kwargs: object) -> CommandResult:
        barrier.wait(timeout=5)
        return CommandResult(0, "ok", "")

    cli.exec_file.side_effect = exec_file
    sessions: dict[str, str] = {}

    def allocate(queue_name: str, tier: str) -> None:
        sessions[queue_name] = driver.spin_up_worker(
            {"tier_fallback": [tier], "tier_queues": {tier: [queue_name]}},
            "cml-colab",
            queue_name,
            "",
        )

    threads = [
        threading.Thread(target=allocate, args=("gpu-q", "L4")),
        threading.Thread(target=allocate, args=("tpu-q", "V5E1")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    gpu_meta = driver.session_metadata(sessions["gpu-q"])
    tpu_meta = driver.session_metadata(sessions["tpu-q"])
    assert gpu_meta["session_name"] == sessions["gpu-q"]
    assert gpu_meta["tier"] == "L4"
    assert gpu_meta["queues"] == ["gpu-q"]
    assert tpu_meta["session_name"] == sessions["tpu-q"]
    assert tpu_meta["tier"] == "V5E1"
    assert tpu_meta["queues"] == ["tpu-q"]
    assert gpu_meta["worker_id"] != tpu_meta["worker_id"]


def test_post_create_transient_failure_unassigns_new_unnamed_orphan() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.side_effect = [
        [],
        [ColabSession("?", "new-ep", "L4", "standard", "GPU")],
    ]
    cli.create_session.side_effect = ColabTransientError("SSLEOFError")
    with pytest.raises(ColabTransientError):
        driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "gpu-q", "")
    cli.unassign_endpoint.assert_called_once_with("new-ep")
    cli.stop_session.assert_not_called()


def test_post_create_cleanup_never_touches_unrelated_endpoints() -> None:
    driver = make_driver()
    cli = driver.cli
    before = ColabSession("?", "old-ep", "L4", "standard", "GPU")
    cli.list_sessions.side_effect = [
        [before],
        [
            before,
            ColabSession("?", "other-tier", "V5E1", "standard", "TPU"),
            ColabSession("manual-foo", "other-name", "L4", "standard", "GPU"),
            ColabSession("?", "new-l4", "L4", "standard", "GPU"),
        ],
    ]
    cli.create_session.side_effect = ColabTransientError("ReadTimeout")
    with pytest.raises(ColabTransientError):
        driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "gpu-q", "")
    cli.unassign_endpoint.assert_called_once_with("new-l4")
    cli.stop_session.assert_not_called()


def test_post_create_failure_stops_new_named_orphan() -> None:
    driver = make_driver()
    cli = driver.cli
    created: list[str] = []
    after: list[ColabSession] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> None:
        created.append(name)
        after.append(ColabSession(name, "new-ep", tier, "standard", "GPU"))
        raise ColabAllocationError("HTTP 503")

    cli.list_sessions.side_effect = lambda: list(after)
    cli.create_session.side_effect = create_session
    result = driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "gpu-q", "")
    assert result is None
    cli.stop_session.assert_called_once_with(created[0])
    cli.unassign_endpoint.assert_not_called()


def test_failed_create_registers_watch_and_reaps_late_orphan_safely() -> None:
    now = [1000.0]
    driver = make_driver(clock=lambda: now[0])
    cli = driver.cli
    cli.list_sessions.return_value = []
    cli.create_session.side_effect = ColabAllocationError("timed out")
    assert driver.spin_up_worker({"tier_fallback": ["V5E1"]}, "cml-colab", "tpu-q", "") is None
    assert len(driver._pending_orphan_watches) == 1
    watch = driver._pending_orphan_watches[0]
    assert watch.expires_at == 1060.0

    unrelated = [
        ColabSession("?", "old-ep", "V5E1", "standard", "TPU"),
        ColabSession("?", "other-tier", "L4", "standard", "GPU"),
        ColabSession("manual-foo", "other-name", "V5E1", "standard", "TPU"),
    ]
    # The pre-existing endpoint must be present in the original snapshot.
    cli.list_sessions.side_effect = [[unrelated[0]], []]
    cli.create_session.side_effect = ColabAllocationError("timed out")
    # Use a fresh driver whose watch contains old-ep as its pre-call snapshot.
    # Raise the account cap so the pre-existing TPU does not skip create_session.
    driver2 = make_driver(clock=lambda: now[0], max_account_tpu=2)
    driver2.cli = cli
    assert driver2.spin_up_worker({"tier_fallback": ["V5E1"]}, "cml-colab", "tpu-q", "") is None
    late = ColabSession("?", "late-ep", "V5E1", "standard", "TPU")
    sessions = [*unrelated, late]
    assert driver2.reap_delayed_orphans(sessions, now[0], inflight_tiers={"V5E1"}) == []
    cli.unassign_endpoint.assert_not_called()
    assert driver2.reap_delayed_orphans(sessions, now[0] + 1) == ["late-ep"]
    cli.unassign_endpoint.assert_called_once_with("late-ep")
    assert driver2._pending_orphan_watches == []


def test_delayed_orphan_retries_then_expires() -> None:
    now = [1000.0]
    driver = make_driver(clock=lambda: now[0])
    cli = driver.cli
    cli.list_sessions.return_value = []
    cli.create_session.side_effect = ColabTransientError("ReadTimeout")
    with pytest.raises(ColabTransientError):
        driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "gpu-q", "")
    orphan = ColabSession("?", "late-ep", "L4", "standard", "GPU")
    cli.unassign_endpoint.side_effect = RuntimeError("temporary failure")
    assert driver.reap_delayed_orphans([orphan], 1001.0) == []
    assert len(driver._pending_orphan_watches) == 1
    cli.unassign_endpoint.side_effect = None
    assert driver.reap_delayed_orphans([orphan], 1002.0) == ["late-ep"]
    assert driver._pending_orphan_watches == []

    cli.list_sessions.return_value = []
    with pytest.raises(ColabTransientError):
        driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "gpu-q", "")
    assert driver.reap_delayed_orphans([], 1060.0) == []
    assert len(driver._pending_orphan_watches) == 1
    assert driver.reap_delayed_orphans([orphan], 1060.1) == []
    assert driver._pending_orphan_watches == []


def test_delayed_reap_preserves_concurrently_appended_watch() -> None:
    now = [1000.0]
    driver = make_driver(clock=lambda: now[0])
    cli = driver.cli
    cli.list_sessions.return_value = []
    cli.create_session.side_effect = ColabAllocationError("timed out")
    driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "gpu-q", "")
    orphan = ColabSession("?", "late-ep", "L4", "standard", "GPU")

    def unassign(endpoint: str) -> None:
        driver._watch_delayed_orphan("new-session", "V5E1", set(), [])

    cli.unassign_endpoint.side_effect = unassign
    assert driver.reap_delayed_orphans([orphan], 1001.0) == ["late-ep"]
    assert len(driver._pending_orphan_watches) == 1
    assert driver._pending_orphan_watches[0].session_name == "new-session"


def _multi_driver(**overrides: object) -> tuple[ColabDriver, dict[str, MagicMock]]:
    driver = make_driver(
        accounts=[
            ColabAccountConfig(
                name="a",
                credentials_file="/etc/colab/a.json",
                **{key: value for key, value in overrides.pop("account_a", {}).items()},
            ),
            ColabAccountConfig(
                name="b",
                credentials_file="/etc/colab/b.json",
                **{key: value for key, value in overrides.pop("account_b", {}).items()},
            ),
        ],
        **overrides,
    )
    clis: dict[str, MagicMock] = {}
    for name, slot in list(driver._accounts.items()):
        cli = MagicMock()
        cli.list_sessions.return_value = []
        cli.create_session.return_value = CommandResult(0, "ready", "")
        cli.exec_file.return_value = CommandResult(0, "ok", "")
        cli.unassign_endpoint.return_value = CommandResult(0, "", "")
        clis[name] = cli
        driver._accounts[name] = dataclasses_replace(slot, cli=cli)
    return driver, clis


def _last_create_name(cli: MagicMock) -> str:
    return str(cli.create_session.call_args.args[0])


def test_account_selection_policies() -> None:
    resource = {"tier_fallback": ["L4"]}
    driver, clis = _multi_driver(account_b={"priority": 5})
    driver.spin_up_worker(
        {
            **resource,
            "account_selection_policy": "highest_balance",
            "account_balances": {"a": 3.0, "b": 30.0},
        },
        "cml-colab",
        "q",
        "",
    )
    assert clis["a"].create_session.called is False
    assert clis["b"].create_session.called

    driver, clis = _multi_driver(account_b={"priority": 5})
    driver.spin_up_worker(
        {**resource, "account_selection_policy": "priority"}, "cml-colab", "q", ""
    )
    assert clis["a"].create_session.called and not clis["b"].create_session.called

    driver, clis = _multi_driver()
    driver.spin_up_worker(
        {**resource, "account_selection_policy": "round_robin"}, "cml-colab", "q", ""
    )
    first = _last_create_name(clis["a"])
    driver.spin_up_worker(
        {**resource, "account_selection_policy": "round_robin"}, "cml-colab", "q", ""
    )
    assert [clis["a"].create_session.call_count, clis["b"].create_session.call_count] == [1, 1]
    assert first != _last_create_name(clis["b"])
    # Unknown balances sort after known ones, including zero.
    driver, clis = _multi_driver()
    driver.spin_up_worker({**resource, "account_balances": {"b": 0.0}}, "cml-colab", "q", "")
    assert clis["b"].create_session.called and not clis["a"].create_session.called


def test_failover_to_next_account_in_same_call() -> None:
    resource = {"tier_fallback": ["L4"]}
    # HTTP 412 on a -> b in one spin_up_worker call.
    driver, clis = _multi_driver()
    clis["a"].create_session.side_effect = ColabAllocationError("HTTP 412")
    name = driver.spin_up_worker(resource, "cml-colab", "q", "")
    assert name == _last_create_name(clis["b"])
    assert driver.session_metadata(name)["account"] == "b"
    assert clis["b"].exec_file.call_args.args[0] == name
    clis["a"].exec_file.assert_not_called()

    # a is at its L4 tier limit -> b.
    driver, clis = _multi_driver(account_a={"tier_limits": {"L4": 1}})
    clis["a"].list_sessions.return_value = [
        ColabSession("cml-colab-l4-old", "ep-a", "L4", "standard", "GPU", "a")
    ]
    assert driver.spin_up_worker(resource, "cml-colab", "q", "") == _last_create_name(clis["b"])

    # A transient error on a moves to b instead of aborting the allocation.
    driver, clis = _multi_driver()
    clis["a"].create_session.side_effect = ColabTransientError("SSLEOFError")
    result = driver.spin_up_worker(resource, "cml-colab", "q", "")
    assert result == _last_create_name(clis["b"])

    # When every account is transient the allocation still aborts as transient.
    driver, clis = _multi_driver()
    clis["a"].create_session.side_effect = ColabTransientError("SSLEOFError")
    clis["b"].create_session.side_effect = ColabTransientError("ReadTimeout")
    with pytest.raises(ColabTransientError):
        driver.spin_up_worker(resource, "cml-colab", "q", "")

    # a is below the CU floor -> b.
    driver, clis = _multi_driver()
    result = driver.spin_up_worker(
        {**resource, "account_balances": {"a": 5.0, "b": 100.0}, "min_cu_balance": 10.0},
        "cml-colab",
        "q",
        "",
    )
    assert result == _last_create_name(clis["b"])
    assert not clis["a"].create_session.called


def test_account_tier_cooldown_demotes_but_keeps_fallback() -> None:
    now = [1000.0]
    resource = {"tier_fallback": ["L4"], "account_balances": {"a": 100.0, "b": 1.0}}
    ok = CommandResult(0, "ok", "")
    refused = ColabAllocationError("HTTP 412")

    def counts(clis: dict[str, MagicMock]) -> list[int]:
        return [clis["a"].create_session.call_count, clis["b"].create_session.call_count]

    # Balance alone would always pick a; a 412 demotes it behind b.
    driver, clis = _multi_driver(clock=lambda: now[0])
    clis["a"].create_session.side_effect = [refused, ok]
    driver.spin_up_worker(resource, "cml-colab", "q", "")
    assert counts(clis) == [1, 1]
    driver.spin_up_worker(resource, "cml-colab", "q", "")
    assert counts(clis) == [1, 2]

    # The cooldown is scoped to (account, tier): a TPU request still prefers a.
    driver.spin_up_worker(
        {"tier_fallback": ["V5E1"], "account_balances": resource["account_balances"]},
        "cml-colab",
        "q",
        "",
    )
    assert clis["a"].create_session.call_args.args[1] == "V5E1"

    # When nobody else can serve, the cooling account is still tried.
    driver, clis = _multi_driver(clock=lambda: now[0])
    clis["a"].create_session.side_effect = [refused, ok]
    clis["b"].create_session.side_effect = ColabAllocationError("HTTP 503")
    assert driver.spin_up_worker(resource, "cml-colab", "q", "") is None
    now[0] += 1
    assert driver.spin_up_worker(resource, "cml-colab", "q", "") == _last_create_name(clis["a"])

    # A success clears the cooldown, and an expired one no longer demotes.
    driver, clis = _multi_driver(clock=lambda: now[0])
    assert driver.spin_up_worker(resource, "cml-colab", "q", "") == _last_create_name(clis["a"])
    assert driver._account_tier_cooldown == {}
    driver._note_account_tier_failure("a", "L4")
    now[0] += 121.0
    assert driver.spin_up_worker(resource, "cml-colab", "q", "") == _last_create_name(clis["a"])


def test_list_all_sessions_never_treats_failed_account_as_empty() -> None:
    driver, clis = _multi_driver()
    clis["a"].list_sessions.return_value = [
        ColabSession("cml-colab-l4-a", "ep-a", "L4", "standard", "GPU", "a")
    ]
    clis["b"].list_sessions.return_value = [
        ColabSession("cml-colab-l4-b", "ep-b", "L4", "standard", "GPU", "b")
    ]
    combined = driver.list_all_sessions()
    assert [session.name for session in combined] == ["cml-colab-l4-a", "cml-colab-l4-b"]
    assert [session.account for session in combined] == ["a", "b"]

    clis["b"].list_sessions.side_effect = ColabTransientError("SSLEOFError")
    with pytest.raises(ColabTransientError, match="account b"):
        driver.list_all_sessions()
    # Allocation refuses outright only when no account can be listed; a healthy
    # account is still used and the failed one is excluded.
    assert driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "q", "") == (
        _last_create_name(clis["a"])
    )
    clis["b"].create_session.assert_not_called()
    clis["a"].list_sessions.side_effect = ColabTransientError("SSLEOFError")
    with pytest.raises(ColabTransientError):
        driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "q", "")


def test_failed_bootstrap_stops_session_on_owning_account() -> None:
    driver, clis = _multi_driver()
    clis["a"].create_session.side_effect = ColabAllocationError("HTTP 412")
    clis["b"].exec_file.side_effect = ColabCommandError("agent failed")
    assert driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "q", "") is None
    name = _last_create_name(clis["b"])
    clis["b"].stop_session.assert_called_once_with(name)
    clis["a"].stop_session.assert_not_called()


def test_spin_down_routes_to_owning_account() -> None:
    driver, clis = _multi_driver()
    driver.register_session_account("cml-colab-l4-b1", "b")
    driver.spin_down_worker("cml-colab-l4-b1")
    clis["b"].stop_session.assert_called_once_with("cml-colab-l4-b1")
    clis["b"].list_sessions.assert_called()
    clis["a"].stop_session.assert_not_called()
    assert driver.account_for_session("cml-colab-l4-b1") == "b"
    with pytest.raises(ValueError):
        driver.spin_down_worker("manual-l4")


def test_delayed_orphan_reap_is_isolated_per_account() -> None:
    now = [1000.0]
    driver, clis = _multi_driver(clock=lambda: now[0])
    # Only a fails its create, with nothing visible yet: one watch owned by a.
    clis["a"].create_session.side_effect = ColabAllocationError("timed out")
    driver.spin_up_worker({"tier_fallback": ["V5E1"]}, "cml-colab", "q", "")
    assert [watch.account for watch in driver._pending_orphan_watches] == ["a"]
    foreign = ColabSession("?", "ep-b", "V5E1", "standard", "TPU", "b")
    own = ColabSession("?", "ep-a", "V5E1", "standard", "TPU", "a")
    # The same-tier [?] endpoint listed by b is not a's orphan: never touched.
    assert driver.reap_delayed_orphans([foreign], now[0] + 1) == []
    clis["a"].unassign_endpoint.assert_not_called()
    clis["b"].unassign_endpoint.assert_not_called()
    # An untagged listing from the legacy single-account path is not a's either.
    untagged = ColabSession("?", "ep-x", "V5E1", "standard", "TPU")
    assert driver.reap_delayed_orphans([untagged], now[0] + 1) == []
    clis["a"].unassign_endpoint.assert_not_called()

    assert driver.reap_delayed_orphans([own, foreign], now[0] + 2) == ["ep-a"]
    clis["a"].unassign_endpoint.assert_called_once_with("ep-a")
    clis["b"].unassign_endpoint.assert_not_called()
    assert driver._pending_orphan_watches == []


def test_multi_account_round_robin_advances_once_across_multi_tier_call() -> None:
    driver, clis = _multi_driver(
        account_selection_policy="round_robin",
        account_tier_cooldown_seconds=0.0,
    )
    order: list[str] = []

    def fail(name: str):
        def _side_effect(session_name: str, tier: str, *, high_mem: bool = False):
            order.append(f"{name}:{tier}")
            raise ColabAllocationError("503")

        return _side_effect

    clis["a"].create_session.side_effect = fail("a")
    clis["b"].create_session.side_effect = fail("b")
    assert driver.spin_up_worker({"tier_fallback": ["G4", "A100"]}, "cml-colab", "q", "") is None
    assert order == ["a:G4", "b:G4", "a:A100", "b:A100"]
    order.clear()
    assert driver.spin_up_worker({"tier_fallback": ["G4", "A100"]}, "cml-colab", "q", "") is None
    assert order == ["b:G4", "a:G4", "b:A100", "a:A100"]


def _record_attempts(cli: MagicMock) -> list[str]:
    attempted: list[str] = []

    def create_session(name: str, tier: str, high_mem: bool = False) -> CommandResult:
        attempted.append(tier)
        return CommandResult(0, "ready", "")

    cli.create_session.side_effect = create_session
    _capture_exec(cli)
    return attempted


def test_max_account_gpu_counts_every_tier_and_blocks_all_gpu_tiers() -> None:
    driver = make_driver(max_account_gpu=2)
    cli = driver.cli
    cli.list_sessions.return_value = [
        ColabSession("manual-t4", "ep-1", "T4", "standard", "GPU"),
        ColabSession("manual-a100", "ep-2", "A100", "standard", "GPU"),
    ]
    attempted = _record_attempts(cli)
    assert driver.spin_up_worker({"tier_fallback": ["L4", "G4"]}, "cml-colab", "q", "") is None
    assert attempted == []
    # A TPU session is not a GPU session: the TPU cap has its own counter.
    cli.list_sessions.return_value.append(
        ColabSession("manual-v5e", "ep-3", "V5E1", "standard", "TPU")
    )
    assert driver.spin_up_worker({"tier_fallback": ["L4"]}, "cml-colab", "q", "") is None
    # Three sessions, two of them GPU: one slot is left for a GPU tier.
    cli.list_sessions.return_value = [
        ColabSession("manual-v5e", "ep-3", "V5E1", "standard", "TPU"),
        ColabSession("manual-t4", "ep-1", "T4", "standard", "GPU"),
    ]
    name = driver.spin_up_worker({"tier_fallback": ["L4", "G4"]}, "cml-colab", "q", "")
    assert attempted == ["L4"] and name is not None


def test_max_account_tpu_defaults_to_one_and_none_is_unlimited() -> None:
    driver = make_driver()
    cli = driver.cli
    cli.list_sessions.return_value = [ColabSession("manual-v5e", "ep-3", "V5E1", "standard", "TPU")]
    attempted = _record_attempts(cli)
    assert driver.spin_up_worker({"tier_fallback": ["V5E1"]}, "cml-colab", "q", "") is None
    assert attempted == []
    # The resource of a standalone run can lift the cap for this allocation.
    name = driver.spin_up_worker(
        {"tier_fallback": ["V5E1"], "max_account_tpu": None}, "cml-colab", "q", ""
    )
    assert attempted == ["V5E1"] and name is not None
    unlimited = make_driver(max_account_tpu=None)
    unlimited.cli.list_sessions.return_value = list(cli.list_sessions.return_value)
    attempted = _record_attempts(unlimited.cli)
    assert unlimited.spin_up_worker({"tier_fallback": ["V5E1"]}, "cml-colab", "q", "") is not None
    assert attempted == ["V5E1"]


def test_tier_limits_are_per_tier_and_normalize_keys() -> None:
    driver = make_driver(tier_limits={"l4": 1, "a100": 1})
    cli = driver.cli
    cli.list_sessions.return_value = [ColabSession("manual-l4", "ep-1", "L4", "standard", "GPU")]
    attempted = _record_attempts(cli)
    name = driver.spin_up_worker({"tier_fallback": ["L4", "A100"]}, "cml-colab", "q", "")
    assert attempted == ["A100"] and name is not None


def test_tier_min_cu_balance_blocks_only_the_priced_tier() -> None:
    driver = make_driver(tier_min_cu_balance={"G4": 100.0, "A100": 100.0, "H100": 150.0})
    cli = driver.cli
    cli.list_sessions.return_value = []
    attempted = _record_attempts(cli)
    resource = {
        "tier_fallback": ["G4", "A100", "H100", "L4"],
        "tier_min_cu_balance": {"G4": 100.0, "A100": 100.0, "H100": 150.0, "L4": 0.0},
        "account_balances": {"default": 99.0},
        "min_cu_balance": 0.0,
    }
    name = driver.spin_up_worker(resource, "cml-colab", "q", "")
    assert attempted == ["L4"] and name is not None
    attempted.clear()
    # With no reading at all the floor cannot be judged, so nothing is blocked.
    resource["account_balances"] = {}
    driver.spin_up_worker(resource, "cml-colab", "q", "")
    assert attempted == ["G4"]


def test_non_allocation_create_error_follows_account_failure_policy() -> None:
    # An unexpected CLI error is not a capacity refusal. Multi-account mode
    # isolates it to that account; standalone mode stops instead of burning
    # through every remaining tier.
    error = RuntimeError("local CLI crashed")
    driver, clis = _multi_driver()
    clis["a"].create_session.side_effect = error
    resource = {"tier_fallback": ["L4", "T4"]}
    result = driver.spin_up_worker(resource, "cml-colab", "q", "")
    assert result == _last_create_name(clis["b"])
    assert clis["a"].create_session.call_count == 1
    assert clis["b"].create_session.call_count == 1
    assert driver.session_metadata(result)["account"] == "b"

    standalone = make_driver()
    standalone.cli.list_sessions.return_value = []
    standalone.cli.create_session.side_effect = error
    assert standalone.spin_up_worker(resource, "cml-colab", "q", "") is None
    assert standalone.cli.create_session.call_count == 1
    assert standalone.cli.create_session.call_args.args[1] == "L4"
