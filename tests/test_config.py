from __future__ import annotations

from pathlib import Path

import pytest

from clearml_colab_autoscaler.config import ConfigError, ScalerConfig, load_config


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
