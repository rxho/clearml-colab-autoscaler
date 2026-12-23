from __future__ import annotations

from pathlib import Path

import pytest

from clearml_colab_autoscaler.config import (
    ColabAccountConfig,
    ConfigError,
    ScalerConfig,
    load_config,
)


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_data_cache_section_parses_with_defaults(tmp_path: Path) -> None:
    config = load_config(
        write_yaml(
            tmp_path,
            (
                "scaler:\n"
                "  queues: [q0]\n"
                "data_cache:\n"
                "  enable_prefetch: true\n"
                "  cache_root: /content/clearml_data_cache\n"
                "  mount_root: /data\n"
                "  min_free_gb: 30\n"
                "  min_free_pct: 20\n"
                "  max_cache_gb: 500\n"
                "  connections: 8\n"
                "  poll_interval_seconds: 5\n"
                "  lookahead: 5\n"
                "  local_map:\n"
                "    keepme: /mnt/datasets/keepme\n"
                "  local_search_dirs: [/mnt/scratch]\n"
            ),
        ),
        environ={},
    )
    assert config.enable_data_prefetch is True
    assert config.data_cache_root == "/content/clearml_data_cache"
    assert config.data_mount_root == "/data"
    assert config.data_min_free_gb == 30
    assert config.data_min_free_pct == 20
    assert config.data_max_cache_gb == 500
    assert config.data_download_connections == 8
    assert config.data_prefetch_poll_interval_seconds == 5
    assert config.data_prefetch_lookahead == 5
    assert config.data_local_map == {"keepme": "/mnt/datasets/keepme"}
    assert config.data_local_search_dirs == ["/mnt/scratch"]


def test_data_cache_defaults_are_safe() -> None:
    config = ScalerConfig()
    assert config.enable_data_prefetch is False
    assert config.data_min_free_gb == 25.0
    assert config.data_min_free_pct == 15.0
    assert config.data_max_cache_gb == 0.0
    assert config.data_download_connections == 16
    assert config.data_prefetch_poll_interval_seconds == 15.0
    assert config.data_prefetch_lookahead == 3
    assert config.data_local_map == {}
    assert config.data_local_search_dirs == []


def test_data_cache_env_overrides(tmp_path: Path) -> None:
    config = load_config(
        write_yaml(tmp_path, "scaler:\n  queues: [q0]\ndata_cache:\n  enable_prefetch: false\n"),
        environ={
            "COLAB_SCALER_ENABLE_DATA_PREFETCH": "true",
            "COLAB_SCALER_DATA_CACHE_ROOT": "/tmp/cache",
            "COLAB_SCALER_DATA_MIN_FREE_GB": "40",
            "COLAB_SCALER_DATA_DOWNLOAD_CONNECTIONS": "8",
            "COLAB_SCALER_DATA_LOCAL_MAP": '{"ds": "/data/ds"}',
            "COLAB_SCALER_DATA_LOCAL_SEARCH_DIRS": "/a,/b",
        },
    )
    assert config.enable_data_prefetch is True
    assert config.data_cache_root == "/tmp/cache"
    assert config.data_min_free_gb == 40.0
    assert config.data_download_connections == 8
    assert config.data_local_map == {"ds": "/data/ds"}
    assert config.data_local_search_dirs == ["/a", "/b"]


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"data_min_free_gb": -1.0}, "data_min_free_gb"),
        ({"data_min_free_pct": 100.0}, "data_min_free_pct"),
        ({"data_max_cache_gb": -5.0}, "data_max_cache_gb"),
        ({"data_download_connections": 0}, "data_download_connections"),
        ({"data_prefetch_poll_interval_seconds": 0.0}, "data_prefetch_poll_interval_seconds"),
        ({"data_prefetch_lookahead": 0}, "data_prefetch_lookahead"),
    ],
)
def test_data_cache_validation_rejects_bad_values(
    tmp_path: Path,
    overrides: dict,
    needle: str,
) -> None:
    path = write_yaml(tmp_path, "scaler:\n  queues: [q0]\n")
    config = load_config(path, environ={})
    values = {name: getattr(config, name) for name in ScalerConfig.__dataclass_fields__}
    values.update(overrides)
    bad = ScalerConfig(**values)
    with pytest.raises(ConfigError, match=needle):
        bad.validate()


def _make_config(**overrides: object) -> ScalerConfig:
    config = ScalerConfig()
    values = {name: getattr(config, name) for name in ScalerConfig.__dataclass_fields__}
    values.update(overrides)
    bad = ScalerConfig(**values)  # type: ignore[arg-type]
    bad.validate()
    return bad


def test_tpu_defaults_are_safe() -> None:
    config = ScalerConfig()
    assert config.tpu_resource_name == "tpu"
    assert config.max_account_tpu == 1
    assert config.orphan_recovery_mode == "clone_if_progress"
    assert config.tier_cu_per_hour["V5E1"] == 3.43
    assert config.tier_cu_per_hour["V6E1"] == 6.0
    assert "V5E1" not in config.tier_tdp_watts


def test_mixed_gpu_tpu_queue_fallback_rejected() -> None:
    with pytest.raises(ConfigError, match="single accelerator"):
        _make_config(queue_tier_fallback={"q1": ["L4", "V5E1"]})


def test_tier_queue_family_mismatch_rejected() -> None:
    qtf = {"gpu-q": ["L4"], "tpu-q": ["V5E1"]}
    with pytest.raises(ConfigError, match="other accelerator"):
        _make_config(queue_tier_fallback=qtf, tier_queues={"V5E1": ["gpu-q"]})
    with pytest.raises(ConfigError, match="other accelerator"):
        _make_config(queue_tier_fallback=qtf, tier_queues={"L4": ["tpu-q"]})
    ok = _make_config(queue_tier_fallback=qtf, tier_queues={"V5E1": ["tpu-q"]})
    assert ok.tier_queues == {"V5E1": ["tpu-q"]}


def test_upgrade_family_mix_rejected() -> None:
    with pytest.raises(ConfigError, match="cross-family"):
        _make_config(upgrade_from_tiers=["T4"], upgrade_to_tiers=["V5E1"])
    ok = _make_config(upgrade_from_tiers=["V5E1"], upgrade_to_tiers=["V6E1"])
    assert ok.upgrade_to_tiers == ["V6E1"]


def test_tpu_field_validation() -> None:
    with pytest.raises(ConfigError, match="tpu_resource_name"):
        _make_config(tpu_resource_name="tpu:bad")
    with pytest.raises(ConfigError, match="max_account_tpu"):
        _make_config(max_account_tpu=-1)
    with pytest.raises(ConfigError, match="orphan_recovery_mode"):
        _make_config(orphan_recovery_mode="nonsense")
    normalized = _make_config(orphan_recovery_mode="  ALWAYS_CLONE ")
    assert normalized.orphan_recovery_mode == "always_clone"


def test_isolation_check_runs_after_normalization() -> None:
    # Regression: the accelerator-isolation check must run at the end of
    # validate(), after comma-separated string mappings have been normalized
    # into lists. Checking the raw form would iterate single characters and
    # silently accept a mixed-family queue.
    with pytest.raises(ConfigError, match="single accelerator"):
        _make_config(queue_tier_fallback={"q1": "l4, v5e1"})
    with pytest.raises(ConfigError, match="other accelerator"):
        _make_config(
            queue_tier_fallback={"gpu-q": "L4", "tpu-q": "V5E1"},
            tier_queues={"v5e1": "gpu-q"},
        )
    # Normalization itself still works and the same-family mix passes.
    ok = _make_config(queue_tier_fallback={"tpu-q": "v5e1"}, tier_queues={"v5e1": "tpu-q"})
    assert ok.queue_tier_fallback == {"tpu-q": ["V5E1"]}
    assert ok.tier_queues == {"V5E1": ["tpu-q"]}


def test_tpu_tier_cannot_watch_undeclared_gpu_queues() -> None:
    # Regression: queues with no queue_tier_fallback entry belong to the
    # default GPU fallback family (or the upgrade lane's target tiers); a TPU
    # tier must never watch them.
    with pytest.raises(ConfigError, match="other accelerator"):
        _make_config(
            queue_tier_fallback={"tpu-q": ["V5E1"]},
            tier_queues={"V5E1": ["gpu-mid-p1"]},
        )
    with pytest.raises(ConfigError, match="other accelerator"):
        _make_config(
            queue_tier_fallback={"tpu-q": ["V5E1"]},
            tier_queues={"V5E1": ["gpu-upgrade"]},
        )
    # ...while GPU tiers keep watching the same undeclared queues legally.
    ok = _make_config(
        queue_tier_fallback={"tpu-q": ["V5E1"]},
        tier_queues={"L4": ["gpu-mid-p1", "gpu-upgrade"]},
    )
    assert ok.tier_queues == {"L4": ["gpu-mid-p1", "gpu-upgrade"]}


def test_async_spin_up_defaults_and_env_override(tmp_path: Path) -> None:
    assert ScalerConfig().async_spin_up is True
    path = write_yaml(tmp_path, "scaler:\n  queues: [q0]\n")
    config = load_config(path, environ={"COLAB_SCALER_ASYNC_SPIN_UP": "false"})
    assert config.async_spin_up is False


def test_monitor_forward_logs_default_and_env_override(tmp_path: Path) -> None:
    assert ScalerConfig().monitor_forward_logs is True
    path = write_yaml(tmp_path, "scaler:\n  queues: [q0]\n")
    config = load_config(path, environ={"COLAB_SCALER_MONITOR_FORWARD_LOGS": "false"})
    assert config.monitor_forward_logs is False


def test_create_timeout_and_orphan_delay_config(tmp_path: Path) -> None:
    defaults = ScalerConfig()
    assert defaults.create_request_timeout_seconds == 300.0
    assert defaults.orphan_cleanup_delay_seconds == 60.0
    path = write_yaml(
        tmp_path,
        "colab:\n  create_request_timeout_seconds: 450\n"
        "scaler:\n  orphan_cleanup_delay_seconds: 90\n",
    )
    config = load_config(path, environ={})
    assert config.create_request_timeout_seconds == 450.0
    assert config.orphan_cleanup_delay_seconds == 90.0
    overridden = load_config(
        path,
        environ={
            "CLEARML_COLAB_CREATE_REQUEST_TIMEOUT": "240.5",
            "CLEARML_COLAB_ORPHAN_CLEANUP_DELAY_SECONDS": "30",
        },
    )
    assert overridden.create_request_timeout_seconds == 240.5
    assert overridden.orphan_cleanup_delay_seconds == 30.0
    for value in (0, -1):
        with pytest.raises(ConfigError, match="create_request_timeout_seconds"):
            _make_config(create_request_timeout_seconds=value)
    with pytest.raises(ConfigError, match="orphan_cleanup_delay_seconds"):
        _make_config(orphan_cleanup_delay_seconds=-0.1)


ACCOUNTS_YAML = (
    "colab:\n"
    "  accounts:\n"
    "    - name: primary\n"
    "      credentials_file: /etc/colab/primary/adc.json\n"
    "      max_l4: 2\n"
    "    - name: spare\n"
    "      credentials_file: /etc/colab/spare/adc.json\n"
    "      max_l4: 1\n"
    "      max_tpu: 0\n"
    "      priority: 3\n"
    "scaler:\n"
    "  queues: [q0]\n"
    "  account_selection_policy: round_robin\n"
)


def test_accounts_load_from_yaml_and_resolve_isolated_stores(tmp_path: Path) -> None:
    config = load_config(
        write_yaml(tmp_path, ACCOUNTS_YAML),
        environ={},
    )
    assert [account.name for account in config.accounts] == ["primary", "spare"]
    assert config.account_selection_policy == "round_robin"
    resolved = config.resolved_accounts()
    assert resolved[1].max_l4 == 1
    assert resolved[1].max_tpu == 0
    assert resolved[0].max_l4 == 2
    # Two enabled accounts with credentials never share the default store.
    assert resolved[0].config_path == str(
        Path(config.state_dir) / "accounts" / "primary" / "sessions.json"
    )
    assert resolved[0].config_path != resolved[1].config_path


def test_single_account_resolves_to_default_without_migration(tmp_path: Path) -> None:
    config = load_config(write_yaml(tmp_path, "scaler:\n  queues: [q0]\n"), environ={})
    assert config.accounts == []
    (default,) = config.resolved_accounts()
    assert default.name == "default"
    assert default.config_path == ""  # keeps ~/.config/colab-cli/sessions.json
    assert default.max_l4 == config.max_account_l4

    # One enabled account keeps the primary store even with credentials.
    lone = load_config(
        write_yaml(
            tmp_path,
            "colab:\n  accounts:\n    - name: primary\n"
            "      credentials_file: /etc/colab/primary/adc.json\n",
        ),
        environ={},
    )
    assert lone.resolved_accounts()[0].config_path == ""
    # An explicit path always wins.
    explicit = load_config(
        write_yaml(
            tmp_path,
            "colab:\n  accounts:\n    - name: primary\n"
            "      config_path: /var/lib/primary.json\n"
            "      credentials_file: /etc/colab/primary/adc.json\n",
        ),
        environ={},
    )
    assert explicit.resolved_accounts()[0].config_path == "/var/lib/primary.json"


def test_accounts_json_env_override(tmp_path: Path) -> None:
    config = load_config(
        write_yaml(tmp_path, "scaler:\n  queues: [q0]\n"),
        environ={
            "COLAB_SCALER_ACCOUNTS": (
                '[{"name": "envacc", "max_l4": 3, "max_tpu": null, "enabled": true}]'
            ),
            "COLAB_SCALER_ACCOUNT_SELECTION_POLICY": " Priority ",
        },
    )
    assert config.account_selection_policy == "priority"
    (account,) = config.accounts
    assert account.name == "envacc"
    assert account.max_l4 == 3
    assert account.max_tpu is None
    assert account.enabled is True


def test_account_config_rejections(tmp_path: Path) -> None:
    account = dict(name="a", credentials_file="/etc/colab/a.json")
    other = dict(name="b", credentials_file="/etc/colab/b.json")
    with pytest.raises(ConfigError, match="unknown account keys"):
        load_config(
            write_yaml(tmp_path, "colab:\n  accounts:\n    - {name: a, typo: 1}\n"),
            environ={},
        )
    with pytest.raises(ConfigError, match="must be a string"):
        load_config(write_yaml(tmp_path, "colab:\n  accounts:\n    - {name: 5}\n"), environ={})
    with pytest.raises(ConfigError, match="must be an integer"):
        load_config(
            write_yaml(tmp_path, "colab:\n  accounts:\n    - {name: a, max_l4: 1.5}\n"),
            environ={},
        )
    with pytest.raises(ConfigError, match="account_selection_policy"):
        load_config(
            write_yaml(tmp_path, "scaler:\n  queues: [q0]\n  account_selection_policy: x\n"),
            environ={},
        )
    with pytest.raises(ConfigError, match="invalid account name"):
        _make_config(accounts=[ColabAccountConfig(name="bad name")])
    with pytest.raises(ConfigError, match="duplicate account name"):
        _make_config(accounts=[ColabAccountConfig("a"), ColabAccountConfig("a")])
    with pytest.raises(ConfigError, match="auth_mode"):
        _make_config(accounts=[ColabAccountConfig("a", auth_mode="browser")])
    with pytest.raises(ConfigError, match="max_tpu must be >= 0"):
        _make_config(accounts=[ColabAccountConfig("a", max_tpu=-1)])
    with pytest.raises(ConfigError, match="at least one Colab account must be enabled"):
        _make_config(accounts=[ColabAccountConfig("a", enabled=False)])
    # Both resolve to "" and would corrupt the shared default session store.
    with pytest.raises(ConfigError, match="unique config_path"):
        _make_config(accounts=[ColabAccountConfig("a"), ColabAccountConfig("b")])
    with pytest.raises(ConfigError, match="unique config_path"):
        _make_config(
            accounts=[
                ColabAccountConfig(config_path="/tmp/shared.json", **account),
                ColabAccountConfig(config_path="/tmp/shared.json", **other),
            ]
        )
    with pytest.raises(ConfigError, match="unique credentials_file"):
        _make_config(
            accounts=[
                ColabAccountConfig("a", credentials_file="/etc/colab/a.json"),
                ColabAccountConfig("b", credentials_file="/etc/colab/a.json"),
            ]
        )
    # A disabled account never counts toward the uniqueness rules.
    ok = _make_config(
        accounts=[
            ColabAccountConfig("a"),
            ColabAccountConfig("b", enabled=False),
        ]
    )
    assert [entry.name for entry in ok.resolved_accounts()] == ["a"]


def test_metrics_and_webhook_env_overrides(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, "scaler:\n  queues: [q0]\n")
    config = load_config(
        path,
        environ={
            "COLAB_SCALER_METRICS_PORT": "9100",
            "COLAB_SCALER_METRICS_BIND": "127.0.0.1",
            "COLAB_SCALER_HEALTH_STALE_SECONDS": "60",
            "COLAB_SCALER_WEBHOOK_URL": "https://example.com/hook/x",
            "COLAB_SCALER_WEBHOOK_FORMAT": "Slack",
            "COLAB_SCALER_WEBHOOK_COOLDOWN_SECONDS": "0",
            "COLAB_SCALER_WEBHOOK_TIMEOUT_SECONDS": "2.5",
        },
    )
    assert config.metrics_port == 9100 and isinstance(config.metrics_port, int)
    assert config.metrics_bind == "127.0.0.1"
    assert config.health_stale_seconds == 60.0
    assert config.webhook_url == "https://example.com/hook/x"
    assert config.webhook_format == "slack"
    assert config.webhook_cooldown_seconds == 0.0
    assert config.webhook_timeout_seconds == 2.5
