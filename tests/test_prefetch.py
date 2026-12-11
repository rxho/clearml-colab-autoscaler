from __future__ import annotations

import io
import logging
import tarfile
from pathlib import Path
from typing import Any

import pytest

import clearml_colab_autoscaler.prefetch as prefetch
from clearml_colab_autoscaler.dataset_cache import DatasetCache
from clearml_colab_autoscaler.prefetch import DataPrefetcher, PrefetchTickSummary


class _FakeEntityList:
    """ClearML returns non-list iterables; the prefetcher must tolerate them."""

    def __init__(self, items: list[Any]) -> None:
        self._items = list(items)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


class NS:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


DATASETS_YAML = (
    "datasets:\n"
    "  {key}:\n"
    "    url: https://storage.example.com/{key}.tar.gz\n"
    "    format: tar.gz\n"
)


def task_object(task_id: str, yaml_text: str | None) -> NS:
    configuration = None
    if yaml_text is not None:
        configuration = [NS(name="datasets", value=yaml_text)]
    return NS(id=task_id, name=f"task-{task_id}", configuration=configuration)


class FakeApi:
    def __init__(
        self,
        queues: list[NS] | None = None,
        tasks_by_id: dict[str, NS] | None = None,
        workers: list[NS] | None = None,
    ) -> None:
        self.task_queries: list[list[str]] = []
        self._queues = queues or []
        self._tasks = tasks_by_id or {}
        self._workers = workers or []
        self.queues = NS(get_all=lambda: NS(queues=_FakeEntityList(self._queues)))
        self.workers = NS(get_all=lambda: NS(workers=_FakeEntityList(self._workers)))
        self.tasks = NS(get_all=self._get_all_tasks)

    def _get_all_tasks(self, **kwargs: object) -> NS:
        ids = [str(value) for value in (kwargs.get("id") or [])]
        self.task_queries.append(ids)
        return NS(tasks=_FakeEntityList([self._tasks[i] for i in ids if i in self._tasks]))


def patched_downloads(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    def fake_download(url: str, dest_path: object, **_kwargs: object) -> int:
        key = url.rsplit("/", 1)[-1].split(".")[0]
        calls.append(key)
        dest = Path(str(dest_path))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest, "w:gz") as bundle:
            info = tarfile.TarInfo(f"{key}/data.bin")
            info.size = 4
            bundle.addfile(info, io.BytesIO(b"body"))
        return dest.stat().st_size

    monkeypatch.setattr(
        "clearml_colab_autoscaler.dataset_cache.download_file",
        fake_download,
    )


def make_prefetcher(
    tmp_path: Path,
    *,
    queues: list[str],
    api: FakeApi | None = None,
    worker_id: str = "",
    lookahead: int = 3,
    dry_run: bool = False,
) -> tuple[DataPrefetcher, DatasetCache]:
    cache = DatasetCache(
        tmp_path / "cache",
        tmp_path / "data",
        min_free_gb=0.0,
        min_free_pct=0.0,
        use_aria2=False,
    )
    prefetcher = DataPrefetcher(
        api or FakeApi(),
        cache,
        queues,
        worker_id=worker_id,
        lookahead=lookahead,
        dry_run=dry_run,
    )
    return prefetcher, cache


def test_prefetch_tick_respects_queue_order_and_lookahead(
    tmp_path: Path,
    monkeypatch,
) -> None:
    downloads: list[str] = []
    patched_downloads(monkeypatch, downloads)
    api = FakeApi(
        queues=[
            NS(name="q-low", entries=_FakeEntityList([NS(task="t3")])),
            NS(name="q-high", entries=_FakeEntityList([NS(task="t1"), NS(task="t2")])),
        ],
        tasks_by_id={
            "t1": task_object("t1", DATASETS_YAML.format(key="alpha")),
            "t2": task_object("t2", DATASETS_YAML.format(key="beta")),
            "t3": task_object("t3", DATASETS_YAML.format(key="gamma")),
        },
    )
    prefetcher, _cache = make_prefetcher(
        tmp_path,
        queues=["q-high", "q-low"],
        api=api,
        lookahead=2,
    )
    summary = prefetcher.tick()
    assert isinstance(summary, PrefetchTickSummary)
    assert summary.pending_tasks == 2  # lookahead caps before touching q-low
    assert summary.datasets_seen == 2
    assert summary.downloaded == 2
    assert summary.errors == 0
    assert api.task_queries == [["t1", "t2"]]
    hydrated = {path.name for path in (tmp_path / "cache" / "ready").glob("*.ready.json")}
    assert hydrated == {"alpha.ready.json", "beta.ready.json"}
    assert downloads == ["alpha", "beta"]


def test_prefetch_dedupes_keys_within_a_tick(tmp_path: Path, monkeypatch) -> None:
    downloads: list[str] = []
    patched_downloads(monkeypatch, downloads)
    api = FakeApi(
        queues=[NS(name="q1", entries=_FakeEntityList([NS(task="t1"), NS(task="t2")]))],
        tasks_by_id={
            "t1": task_object("t1", DATASETS_YAML.format(key="shared")),
            "t2": task_object("t2", DATASETS_YAML.format(key="shared")),
        },
    )
    prefetcher, _cache = make_prefetcher(tmp_path, queues=["q1"], api=api)
    summary = prefetcher.tick()
    assert summary.datasets_seen == 1
    assert summary.downloaded == 1
    assert downloads == ["shared"]


def test_prefetch_protects_running_task_datasets(tmp_path: Path) -> None:
    api = FakeApi(
        queues=[NS(name="q1", entries=_FakeEntityList([NS(task="t1")]))],
        tasks_by_id={
            "t1": task_object("t1", DATASETS_YAML.format(key="next")),
            "run-1": task_object("run-1", DATASETS_YAML.format(key="keepme")),
        },
        workers=[NS(id="worker-7", task=NS(id="run-1"))],
    )
    prefetcher, cache = make_prefetcher(
        tmp_path,
        queues=["q1"],
        api=api,
        worker_id="worker-7",
    )
    seen: dict[str, set[str] | None] = {}
    original = cache.hydrate

    def spy(spec, **kwargs):  # type: ignore[no-untyped-def]
        seen[spec.key] = kwargs.get("protected_keys")
        return original(spec, **kwargs)

    cache.hydrate = spy  # type: ignore[method-assign]
    summary = prefetcher.tick()
    assert summary.datasets_seen == 1
    assert seen["next"] == {"keepme"}


def test_prefetch_tolerates_missing_and_malformed_configs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = FakeApi(
        queues=[NS(name="q1", entries=_FakeEntityList([NS(task="t1"), NS(task="t2")]))],
        tasks_by_id={
            "t1": task_object("t1", None),
            "t2": task_object("t2", "datasets: [broken"),
        },
    )
    prefetcher, _cache = make_prefetcher(tmp_path, queues=["q1"], api=api)
    caplog.set_level(logging.WARNING, logger="clearml_colab_autoscaler.prefetch")
    summary = prefetcher.tick()
    assert summary.datasets_seen == 0
    assert summary.errors == 0
    assert "malformed" in caplog.text


def test_prefetch_dry_run_counts_would_download(tmp_path: Path, monkeypatch) -> None:
    downloads: list[str] = []
    patched_downloads(monkeypatch, downloads)
    api = FakeApi(
        queues=[NS(name="q1", entries=_FakeEntityList([NS(task="t1")]))],
        tasks_by_id={"t1": task_object("t1", DATASETS_YAML.format(key="alpha"))},
    )
    prefetcher, _cache = make_prefetcher(tmp_path, queues=["q1"], api=api, dry_run=True)
    summary = prefetcher.tick()
    assert summary.would_download == 1
    assert summary.downloaded == 0
    assert downloads == []


def test_prefetch_reports_skipped_low_disk(tmp_path: Path) -> None:
    api = FakeApi(
        queues=[NS(name="q1", entries=_FakeEntityList([NS(task="t1")]))],
        tasks_by_id={"t1": task_object("t1", DATASETS_YAML.format(key="alpha"))},
    )
    prefetcher, cache = make_prefetcher(tmp_path, queues=["q1"], api=api)
    cache._disk_usage_fn = lambda _path: NS(total=100 * 1024**3, free=1 * 1024**3)  # type: ignore[method-assign]
    cache.min_free_pct = 90.0
    summary = prefetcher.tick()
    assert summary.skipped_low_disk == 1
    assert summary.downloaded == 0
    assert summary.errors == 0


def test_prefetch_ignores_transient_api_errors(tmp_path: Path) -> None:
    class FlakyApi(FakeApi):
        def __init__(self) -> None:
            super().__init__()
            self.queues = NS(get_all=self._boom)

        def _boom(self) -> NS:
            raise RuntimeError("connection reset")

    prefetcher, _cache = make_prefetcher(tmp_path, queues=["q1"], api=FlakyApi())
    summary = prefetcher.tick()
    assert summary.pending_tasks == 0
    assert summary.errors == 0


def test_cli_once_dry_run(tmp_path: Path, monkeypatch) -> None:
    api = FakeApi(
        queues=[NS(name="q1", entries=_FakeEntityList([NS(task="t1")]))],
        tasks_by_id={"t1": task_object("t1", DATASETS_YAML.format(key="alpha"))},
    )
    monkeypatch.setattr(prefetch, "build_api_client", lambda _config_file=None: api)
    code = prefetch.main(
        [
            "--once",
            "--dry-run",
            "--cache-root",
            str(tmp_path / "cache"),
            "--mount-root",
            str(tmp_path / "data"),
            "--queues",
            "q1",
            "--poll-interval",
            "0",
            "--min-free-gb",
            "0",
            "--min-free-pct",
            "0",
        ]
    )
    assert code == 0
    assert (tmp_path / "cache" / "ready").is_dir()
    assert (tmp_path / "cache" / "staging").is_dir()


def test_cli_parses_local_map_and_search_dirs(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    class CacheSpy(DatasetCache):
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured.update(kwargs)
            captured["args"] = args
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(prefetch, "build_api_client", lambda _config_file=None: FakeApi())
    monkeypatch.setattr(prefetch, "DatasetCache", CacheSpy)
    resident = tmp_path / "resident"
    resident.mkdir()
    code = prefetch.main(
        [
            "--once",
            "--dry-run",
            "--cache-root",
            str(tmp_path / "cache"),
            "--mount-root",
            str(tmp_path / "data"),
            "--local-map",
            f"keepme={resident}",
            "--local-search-dir",
            str(tmp_path / "scratch"),
            "--no-aria2",
            "--max-cache-gb",
            "10",
        ]
    )
    assert code == 0
    assert captured["local_map"] == {"keepme": str(resident)}
    assert captured["local_search_dirs"] == [str(tmp_path / "scratch")]
    assert captured["use_aria2"] is False
    assert captured["max_cache_gb"] == 10.0


def test_cli_env_defaults_and_cli_overrides(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    class CacheSpy(DatasetCache):
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["cache_root"] = args[0]
            captured["mount_root"] = args[1]
            captured.update(kwargs)
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    env_cache = str(tmp_path / "env" / "cache")
    env_data = str(tmp_path / "env" / "data")
    env_scratch = str(tmp_path / "env" / "scratch")
    monkeypatch.setenv("CLEARML_DATA_CACHE_ROOT", env_cache)
    monkeypatch.setenv("CLEARML_DATA_MOUNT_ROOT", env_data)
    monkeypatch.setenv("CLEARML_DATA_MIN_FREE_GB", "7")
    monkeypatch.setenv("CLEARML_DATA_MIN_FREE_PCT", "20")
    monkeypatch.setenv("CLEARML_DATA_CONNECTIONS", "5")
    monkeypatch.setenv("CLEARML_DATA_LOCAL_MAP", '{"fromenv": "/env/path"}')
    monkeypatch.setenv("CLEARML_DATA_SEARCH_DIRS", env_scratch)
    monkeypatch.setattr(prefetch, "build_api_client", lambda _config_file=None: FakeApi())
    monkeypatch.setattr(prefetch, "DatasetCache", CacheSpy)

    prefetch.main(["--once", "--dry-run", "--queues", "q1", "--poll-interval", "0"])
    assert captured["cache_root"] == env_cache
    assert captured["mount_root"] == env_data
    assert captured["min_free_gb"] == 7.0
    assert captured["min_free_pct"] == 20.0
    assert captured["connections"] == 5
    assert captured["local_map"] == {"fromenv": Path("/env/path")}
    assert captured["local_search_dirs"] == [env_scratch]

    # Explicit CLI flags override the injected environment.
    cli_cache = str(tmp_path / "cli" / "cache")
    cli_scratch = str(tmp_path / "cli" / "scratch")
    prefetch.main(
        [
            "--once",
            "--dry-run",
            "--queues",
            "q1",
            "--cache-root",
            cli_cache,
            "--min-free-gb",
            "9",
            "--local-map",
            "fromcli=/cli/path",
            "--local-search-dir",
            cli_scratch,
        ]
    )
    assert captured["cache_root"] == cli_cache
    assert captured["min_free_gb"] == 9.0
    assert captured["local_map"] == {"fromenv": Path("/env/path"), "fromcli": "/cli/path"}
    assert captured["local_search_dirs"] == [env_scratch, cli_scratch]


def test_main_installs_logging_and_emits_tick_summary(
    tmp_path: Path,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(prefetch, "build_api_client", lambda _config_file=None: FakeApi())
    caplog.set_level(logging.INFO)
    prefetch.main(
        [
            "--once",
            "--dry-run",
            "--queues",
            "q1",
            "--cache-root",
            str(tmp_path / "cache"),
            "--mount-root",
            str(tmp_path / "data"),
            "--min-free-gb",
            "0",
            "--min-free-pct",
            "0",
        ]
    )
    assert "prefetch tick" in caplog.text
    assert logging.getLogger("clearml_colab_autoscaler").level == logging.INFO


def test_worker_listing_failure_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = FakeApi()
    api.workers = NS(get_all=lambda: (_ for _ in ()).throw(RuntimeError("connection reset")))
    prefetcher, _cache = make_prefetcher(tmp_path, queues=["q1"], api=api, worker_id="worker-1")
    caplog.set_level(logging.WARNING, logger="clearml_colab_autoscaler.prefetch")
    summary = prefetcher.tick()
    assert summary.errors == 0
    assert "prefetch worker listing failed" in caplog.text
