from __future__ import annotations

from pathlib import Path

import pytest

from clearml_colab_autoscaler.config import (
    ColabAccountConfig,
    ConfigError,
    PoolConfig,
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
                "scaler: {}\n"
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
        write_yaml(tmp_path, "scaler: {}\ndata_cache:\n  enable_prefetch: false\n"),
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
    path = write_yaml(tmp_path, "scaler: {}\n")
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


def _pool(name: str = "main", queues: tuple[str, ...] = ("q0",), **kwargs: object) -> PoolConfig:
    tiers = kwargs.pop("tiers", ("L4",))
    return PoolConfig(name=name, queues=list(queues), tiers=list(tiers), **kwargs)  # type: ignore[arg-type]


def test_default_pool_is_one_cheap_lane() -> None:
    config = ScalerConfig()
    config.validate()
    assert [(pool.name, pool.queues, pool.tiers) for pool in config.pools] == [
        ("default", ["default"], ["L4", "T4"])
    ]
    assert config.all_queues() == ["default"]
    assert config.pool_for_queue("default").name == "default"  # type: ignore[union-attr]
    assert config.pool_for_queue("other") is None
    assert config.pool_by_name("default").tiers == ["L4", "T4"]  # type: ignore[union-attr]
    assert config.pool_by_name("missing") is None
    # Priority and preemption are opt-in: nothing is singled out by default.
    assert config.high_priority_queues == [] and config.preemptible_queues == []
    # Limits are off by default; only the one-TPU-per-account cap is on.
    assert config.tier_limits == {} and config.max_account_gpu is None
    assert config.max_account_tpu == 1 and config.tier_min_cu_balance == {}


def test_mixed_gpu_tpu_pool_rejected() -> None:
    with pytest.raises(ConfigError, match="single accelerator family"):
        _make_config(pools=[_pool(tiers=("L4", "V5E1"))])


def test_queue_owned_by_two_pools_rejected() -> None:
    with pytest.raises(ConfigError, match="owned by both pool"):
        _make_config(pools=[_pool("a"), _pool("b")])
    # The same queue is fine as an extra queue of the second pool.
    ok = _make_config(pools=[_pool("a"), _pool("b", ("q1",), extra_queues=["q0"])])
    assert ok.all_queues() == ["q0", "q1"]


def test_extra_queue_family_mismatch_rejected() -> None:
    tpu = _pool("tpu", ("tpu-q",), tiers=("V5E1",))
    with pytest.raises(ConfigError, match="other accelerator family"):
        _make_config(pools=[_pool("gpu", extra_queues=["tpu-q"]), tpu])
    with pytest.raises(ConfigError, match="other accelerator family"):
        _make_config(
            pools=[_pool("gpu"), _pool("tpu2", ("q1",), tiers=("V6E1",), extra_queues=["q0"])]
        )
    ok = _make_config(
        pools=[_pool("gpu", extra_queues=["q1"]), _pool("low", ("q1",), tiers=("T4",))]
    )
    assert ok.pool_by_name("gpu").extra_queues == ["q1"]  # type: ignore[union-attr]


def test_pool_field_validation() -> None:
    with pytest.raises(ConfigError, match="pools must not be empty"):
        _make_config(pools=[])
    with pytest.raises(ConfigError, match="duplicate pool name"):
        _make_config(pools=[_pool("a"), _pool("a", ("q1",))])
    with pytest.raises(ConfigError, match="must list at least one queue"):
        _make_config(pools=[_pool(queues=())])
    with pytest.raises(ConfigError, match="lists a queue twice"):
        _make_config(pools=[_pool(queues=("q0", "q0"))])
    with pytest.raises(ConfigError, match="must not repeat its own queues"):
        _make_config(pools=[_pool(extra_queues=["q0"])])
    with pytest.raises(ConfigError, match="must list at least one tier"):
        _make_config(pools=[_pool(tiers=())])
    with pytest.raises(ConfigError, match="lists a tier twice"):
        _make_config(pools=[_pool(tiers=("L4", "l4"))])
    with pytest.raises(ConfigError, match="max_workers must be >= 1"):
        _make_config(pools=[_pool(max_workers=0)])
    with pytest.raises(ConfigError, match="idle_timeout_minutes must be >= 0"):
        _make_config(pools=[_pool(idle_timeout_minutes=-1)])
    with pytest.raises(ConfigError, match="min_cu_balance must be >= 0"):
        _make_config(pools=[_pool(min_cu_balance=-0.5)])
    with pytest.raises(ConfigError, match="pool name must be non-empty"):
        _make_config(pools=[_pool("a:b")])
    with pytest.raises(ConfigError, match="queue must be non-empty"):
        _make_config(pools=[_pool(queues=("a/b",))])


def test_pool_normalizes_names_and_tiers() -> None:
    ok = _make_config(pools=[_pool(" GPU ", (" q0 ", "q1"), tiers=("l4", "A100"))])
    pool = ok.pools[0]
    assert pool.name == "GPU" and pool.queues == ["q0", "q1"]
    assert pool.tiers == ["L4", "A100"]


def test_pool_unknown_key_rejected(tmp_path: Path) -> None:
    path = write_yaml(
        tmp_path,
        "pools:\n  - name: main\n    queues: [q0]\n    tiers: [L4]\n    tier: [T4]\n",
    )
    with pytest.raises(ConfigError, match="unknown pool keys: tier"):
        load_config(path, environ={})


def test_priority_and_preemptible_queues_must_be_owned() -> None:
    with pytest.raises(
        ConfigError, match="high_priority_queues names queue\\(s\\) no pool owns: q9"
    ):
        _make_config(pools=[_pool()], high_priority_queues=["q9"])
    with pytest.raises(ConfigError, match="preemptible_queues names queue\\(s\\) no pool owns: q9"):
        _make_config(pools=[_pool()], preemptible_queues=["q9"])
    ok = _make_config(pools=[_pool()], high_priority_queues=["q0"], preemptible_queues=["q0"])
    assert ok.high_priority_queues == ["q0"]


def test_pools_load_from_yaml_and_env(tmp_path: Path) -> None:
    path = write_yaml(
        tmp_path,
        "pools:\n"
        "  - name: gpu\n"
        "    queues: [gpu-q]\n"
        "    tiers: [L4, T4]\n"
        "    max_workers: 3\n"
        "  - name: tpu\n"
        "    queues: [tpu-q]\n"
        "    tiers: [V5E1]\n",
    )
    config = load_config(path, environ={})
    assert [pool.name for pool in config.pools] == ["gpu", "tpu"]
    assert config.pools[0].max_workers == 3
    assert config.pools[1].is_tpu()
    overridden = load_config(
        path,
        environ={"COLAB_SCALER_POOLS": '[{"name": "env", "queues": ["env-q"], "tiers": ["A100"]}]'},
    )
    assert [pool.name for pool in overridden.pools] == ["env"]


def test_pool_derived_helpers() -> None:
    config = _make_config(
        pools=[
            _pool("gpu", ("gpu-q",), tiers=("G4",), idle_timeout_minutes=20, min_cu_balance=50),
            _pool("low", ("low-q",), tiers=("L4", "T4"), extra_queues=["gpu-q"]),
            _pool("tpu", ("tpu-q",), tiers=("V5E1",), idle_timeout_minutes=0),
        ],
        idle_timeout_minutes=10,
        enable_gpu_upgrade=True,
        upgrade_queue="upgrade-q",
        upgrade_to_tiers=["L4"],
        min_cu_balance=1,
        tier_min_cu_balance={"l4": 5, "G4": 2},
    )
    assert config.tier_min_cu_balance == {"L4": 5.0, "G4": 2.0}
    # Pool order is the global priority order; extra queues do not repeat.
    assert config.all_queues() == ["gpu-q", "low-q", "tpu-q"]
    assert config.pool_for_queue("low-q").name == "low"  # type: ignore[union-attr]
    assert config.worker_queues_for_pool(config.pool_by_name("low"), "L4") == [  # type: ignore[arg-type]
        "upgrade-q",
        "low-q",
        "gpu-q",
    ]
    assert config.worker_queues_for_pool(config.pool_by_name("low"), "T4") == ["low-q", "gpu-q"]  # type: ignore[arg-type]
    assert config.worker_queues_for_pool(config.pool_by_name("gpu"), "G4") == ["gpu-q"]  # type: ignore[arg-type]
    assert config.effective_idle_timeout_minutes("gpu") == 20
    assert config.effective_idle_timeout_minutes("low") == 10
    assert config.effective_idle_timeout_minutes("tpu") == 0
    assert config.effective_idle_timeout_minutes(None) == 10
    assert config.is_keep_warm("tpu")
    assert not config.is_keep_warm("gpu") and not config.is_keep_warm(None)
    # The strictest of global, pool, and tier floors wins.
    assert config.effective_min_cu_balance("G4", config.pool_by_name("gpu")) == 50  # type: ignore[arg-type]
    assert config.effective_min_cu_balance("G4") == 2
    assert config.effective_min_cu_balance("L4", config.pool_by_name("low")) == 5  # type: ignore[arg-type]
    assert config.effective_min_cu_balance("T4", None) == 1


def test_generalized_account_limits_normalize_and_validate() -> None:
    config = _make_config(
        tier_limits={"l4": 2, " A100": 1},
        max_account_gpu=4,
        max_account_tpu=None,
        tier_min_cu_balance={"g4": 100},
    )
    assert config.tier_limits == {"L4": 2, "A100": 1}
    assert config.max_account_gpu == 4 and config.max_account_tpu is None
    assert config.tier_min_cu_balance == {"G4": 100.0}
    for label, values in (
        ("tier_limits\\[L4\\] must be an integer >= 0", {"tier_limits": {"L4": -1}}),
        ("tier_limits\\[L4\\] must be an integer >= 0", {"tier_limits": {"L4": 1.5}}),
        ("max_account_gpu must be >= 0", {"max_account_gpu": -1}),
        ("max_account_tpu must be >= 0", {"max_account_tpu": -1}),
        ("tier_min_cu_balance", {"tier_min_cu_balance": {"G4": -1.0}}),
    ):
        with pytest.raises(ConfigError, match=label):
            _make_config(**values)  # type: ignore[arg-type]


def test_account_limits_merge_on_top_of_global_limits() -> None:
    config = _make_config(
        tier_limits={"L4": 2, "A100": 1},
        max_account_gpu=4,
        accounts=[
            ColabAccountConfig("a", config_path="/tmp/a.json", tier_limits={"L4": 1}, max_gpu=2),
            ColabAccountConfig("b", config_path="/tmp/b.json"),
        ],
    )
    first, second = config.resolved_accounts()
    assert first.tier_limits == {"L4": 1, "A100": 1}
    assert first.max_gpu == 2 and first.max_tpu == 1
    assert second.tier_limits == {"L4": 2, "A100": 1}
    assert second.max_gpu == 4


def test_removed_keys_are_rejected(tmp_path: Path) -> None:
    # The pre-0.10 fields are gone for good: a leftover key is a hard error.
    for text, key in (
        ("scaler:\n  queues: [q0]\n", "scaler.queues"),
        ("scaler:\n  queue_tier_fallback: {q0: [L4]}\n", "scaler.queue_tier_fallback"),
        ("scaler:\n  tier_queues: {L4: [q0]}\n", "scaler.tier_queues"),
        ("scaler:\n  tier_idle_timeout_minutes: {L4: 0}\n", "scaler.tier_idle_timeout_minutes"),
        ("scaler:\n  high_tier_min_cu_balance: 10\n", "scaler.high_tier_min_cu_balance"),
        ("colab:\n  tier_fallback: [L4]\n", "colab.tier_fallback"),
        ("colab:\n  max_account_l4: 2\n", "colab.max_account_l4"),
        ("colab:\n  accounts:\n    - {name: a, max_l4: 1}\n", "max_l4"),
    ):
        with pytest.raises(ConfigError, match=key):
            load_config(write_yaml(tmp_path, text), environ={})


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


def test_async_spin_up_defaults_and_env_override(tmp_path: Path) -> None:
    assert ScalerConfig().async_spin_up is True
    path = write_yaml(tmp_path, "scaler: {}\n")
    config = load_config(path, environ={"COLAB_SCALER_ASYNC_SPIN_UP": "false"})
    assert config.async_spin_up is False


def test_monitor_forward_logs_default_and_env_override(tmp_path: Path) -> None:
    assert ScalerConfig().monitor_forward_logs is True
    path = write_yaml(tmp_path, "scaler: {}\n")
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
    "      tier_limits: {L4: 2}\n"
    "    - name: spare\n"
    "      credentials_file: /etc/colab/spare/adc.json\n"
    "      tier_limits: {L4: 1}\n"
    "      max_gpu: 2\n"
    "      max_tpu: 0\n"
    "      priority: 3\n"
    "scaler:\n"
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
    assert resolved[1].tier_limits == {"L4": 1}
    assert resolved[1].max_gpu == 2
    assert resolved[1].max_tpu == 0
    assert resolved[0].tier_limits == {"L4": 2}
    assert resolved[0].max_gpu is None
    # Two enabled accounts with credentials never share the default store.
    assert resolved[0].config_path == str(
        Path(config.state_dir) / "accounts" / "primary" / "sessions.json"
    )
    assert resolved[0].config_path != resolved[1].config_path


def test_single_account_resolves_to_default_without_migration(tmp_path: Path) -> None:
    config = load_config(write_yaml(tmp_path, "scaler: {}\n"), environ={})
    assert config.accounts == []
    (default,) = config.resolved_accounts()
    assert default.name == "default"
    assert default.config_path == ""  # keeps ~/.config/colab-cli/sessions.json
    assert default.tier_limits == config.tier_limits
    assert default.max_gpu == config.max_account_gpu
    assert default.max_tpu == config.max_account_tpu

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
        write_yaml(tmp_path, "scaler: {}\n"),
        environ={
            "COLAB_SCALER_ACCOUNTS": (
                '[{"name": "envacc", "tier_limits": {"L4": 3}, "max_gpu": null, "enabled": true}]'
            ),
            "COLAB_SCALER_ACCOUNT_SELECTION_POLICY": " Priority ",
        },
    )
    assert config.account_selection_policy == "priority"
    (account,) = config.accounts
    assert account.name == "envacc"
    assert account.tier_limits == {"L4": 3}
    assert account.max_gpu is None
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
            write_yaml(tmp_path, "colab:\n  accounts:\n    - {name: a, max_gpu: 1.5}\n"),
            environ={},
        )
    with pytest.raises(ConfigError, match="account_selection_policy"):
        load_config(
            write_yaml(tmp_path, "scaler:\n  account_selection_policy: x\n"),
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
    path = write_yaml(tmp_path, "scaler: {}\n")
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
