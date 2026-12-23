from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import tarfile
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import clearml_colab_autoscaler.dataset_cache as dataset_cache
from clearml_colab_autoscaler.dataset_cache import (
    DatasetCache,
    DatasetCacheError,
    DatasetSpec,
    DatasetValidationError,
    InsufficientDiskSpaceError,
    declare_datasets,
    ensure_datasets,
    parse_dataset_specs,
    parse_local_map_env,
    parse_search_dirs_env,
    read_task_datasets,
    redact_url,
)

GiB = 1024**3


class NS:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)


class FakeDisk:
    def __init__(self, total: int, free: int) -> None:
        self.total = total
        self.free = free

    def __call__(self, _path: object) -> NS:
        return NS(total=self.total, free=self.free, used=self.total - self.free)


def make_cache(
    tmp_path: Path,
    *,
    mount_root: Path | None = None,
    disk: FakeDisk | None = None,
    **overrides: object,
) -> DatasetCache:
    values: dict[str, object] = {
        "min_free_gb": 0.0,
        "min_free_pct": 0.0,
        "max_cache_gb": 0.0,
        "connections": 4,
        "use_aria2": False,
    }
    if disk is not None:
        values["disk_usage_fn"] = disk
    values.update(overrides)
    return DatasetCache(
        tmp_path / "cache",
        mount_root if mount_root is not None else (tmp_path / "data"),
        **values,  # type: ignore[arg-type]
    )


def forbid_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("network download must not run for local reuse")

    monkeypatch.setattr(dataset_cache, "download_file", boom)


def write_archive(dest: Path, archive: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(archive.read_bytes())
    return archive.stat().st_size


def serving_download(archive: Path):
    def download(url: str, dest_path: object, **_kwargs: object) -> int:
        return write_archive(Path(str(dest_path)), archive)

    return download


def make_tar(tmp_path: Path, name: str, entries: list[tuple[str, bytes]]) -> Path:
    path = tmp_path / name
    with tarfile.open(path, "w:gz") as bundle:
        for member_name, content in entries:
            info = tarfile.TarInfo(member_name)
            info.size = len(content)
            bundle.addfile(info, io.BytesIO(content))
    return path


def make_zip(tmp_path: Path, name: str, entries: list[tuple[str, bytes]]) -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as bundle:
        for member_name, content in entries:
            bundle.writestr(member_name, content)
    return path


# -- parsers and helpers ---------------------------------------------------


def test_parse_dataset_specs_accepts_yaml_wrapper_and_direct_mapping() -> None:
    wrapped = (
        "datasets:\n"
        "  corpus_a:\n"
        "    url: https://storage.example.com/a.tar.gz?X-Amz-Signature=secret\n"
        "    size_gb: 6.5\n"
        "    strip_components: 1\n"
    )
    specs = parse_dataset_specs(wrapped)
    assert set(specs) == {"corpus_a"}
    assert specs["corpus_a"].size_gb == 6.5
    assert specs["corpus_a"].strip_components == 1
    assert specs["corpus_a"].sha256 == ()
    direct = parse_dataset_specs({"corpus_b": {"urls": ["https://example.com/b.zip"]}})
    assert direct["corpus_b"].resolved_format() == "zip"
    assert parse_dataset_specs("") == {}
    assert parse_dataset_specs(None) == {}


def test_parse_dataset_specs_rejects_bad_keys_urls_and_formats() -> None:
    with pytest.raises(DatasetValidationError):
        parse_dataset_specs({"../escape": {"url": "https://example.com/a.tar"}})
    with pytest.raises(DatasetValidationError):
        parse_dataset_specs({"ok key": {"url": "https://example.com/a.tar"}})
    with pytest.raises(DatasetValidationError):
        parse_dataset_specs({"ds": {"url": "ftp://example.com/a.tar"}})
    with pytest.raises(DatasetValidationError):
        parse_dataset_specs({"ds": {"url": "https://example.com/a.tar", "format": "rar"}})
    with pytest.raises(DatasetValidationError):
        parse_dataset_specs(
            {"ds": {"urls": ["https://a/1", "https://a/2"], "sha256": ["x", "y", "z"]}}
        )
    with pytest.raises(DatasetValidationError):
        parse_dataset_specs({"ds": {"no_url_here": True}})


def test_redact_and_fingerprint_ignore_presigned_queries() -> None:
    signed = "https://bucket.example.com/data/ds.tar.gz?X-Amz-Signature=abc&X-Amz-Expires=1#frag"
    assert redact_url(signed) == "https://bucket.example.com/data/ds.tar.gz"
    credentialed = "https://user:pass@bucket.example.com/data/ds.tar.gz?sig=z"
    assert redact_url(credentialed) == "https://bucket.example.com/data/ds.tar.gz"
    one = DatasetSpec(key="k", urls=(signed.replace("abc", "xxx"),), format="tar.gz")
    two = DatasetSpec(key="k", urls=(signed.replace("abc", "yyy"),), format="tar.gz")
    assert one.fingerprint() == two.fingerprint()
    pinned = DatasetSpec(key="k", urls=(signed,), format="tar.gz", sha256=("DEADBEEF",))
    assert pinned.fingerprint() != one.fingerprint()


def test_parse_local_map_and_search_dir_env() -> None:
    mapping = parse_local_map_env('{"a": "/data/a", "b": "/data/b"}')
    assert mapping == {"a": Path("/data/a"), "b": Path("/data/b")}
    mapping = parse_local_map_env("a=/data/a, b=/data/b")
    assert mapping == {"a": Path("/data/a"), "b": Path("/data/b")}
    assert parse_local_map_env("") == {}
    with pytest.raises(DatasetValidationError):
        parse_local_map_env("a=/data/a, broken")
    assert parse_search_dirs_env(f"/one{os.pathsep}/two{os.pathsep} ") == [
        Path("/one"),
        Path("/two"),
    ]
    assert parse_search_dirs_env("") == []


# -- invariant 1: zero-duplication reuse -----------------------------------


def test_local_map_reuse_symlinks_without_any_download(tmp_path: Path, monkeypatch) -> None:
    local = tmp_path / "resident" / "ds1"
    local.mkdir(parents=True)
    (local / "weights.bin").write_bytes(b"weights")
    cache = make_cache(tmp_path, local_map={"ds1": local})
    forbid_downloads(monkeypatch)
    spec = DatasetSpec(key="ds1", urls=("https://example.com/ds1.tar.gz",))
    result = cache.hydrate(spec)
    assert result.source == "local_map"
    mount = tmp_path / "data" / "ds1"
    assert mount.is_symlink()
    assert Path(os.readlink(mount)) == local
    assert not (tmp_path / "cache" / "ready" / "ds1").exists()


def test_search_dirs_discovery_reuses_existing_copy(tmp_path: Path, monkeypatch) -> None:
    found = tmp_path / "scratch" / "ds2"
    found.mkdir(parents=True)
    (found / "data.bin").write_bytes(b"data")
    cache = make_cache(tmp_path, local_search_dirs=[tmp_path / "scratch"])
    forbid_downloads(monkeypatch)
    spec = DatasetSpec(key="ds2", urls=("https://example.com/ds2.tar.gz",))
    result = cache.hydrate(spec)
    assert result.source == "search_dir"
    assert (tmp_path / "data" / "ds2").is_symlink()


def test_cache_hit_updates_last_used_and_never_downloads(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    forbid_downloads(monkeypatch)
    payload = tmp_path / "cache" / "ready" / "ds3"
    payload.mkdir(parents=True)
    (payload / "file.bin").write_bytes(b"payload")
    metadata = {
        "key": "ds3",
        "fingerprint": DatasetSpec(
            key="ds3",
            urls=("https://example.com/ds3.tar",),
        ).fingerprint(),
        "last_used_at": 1.0,
    }
    cache._metadata_path("ds3").write_text(json.dumps(metadata))
    spec = DatasetSpec(key="ds3", urls=("https://example.com/ds3.tar",))
    result = cache.hydrate(spec)
    assert result.source == "cache_hit"
    updated = json.loads(cache._metadata_path("ds3").read_text())
    assert updated["last_used_at"] > 1.0


# -- invariant 2: disk-waterline guard -------------------------------------


def test_disk_guard_skips_prefetch_but_raises_for_foreground(tmp_path: Path) -> None:
    disk = FakeDisk(total=100 * GiB, free=int(9.5 * GiB))
    cache = make_cache(tmp_path, disk=disk, min_free_gb=25.0, min_free_pct=15.0)

    def boom(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("must not download below the waterline")

    monkey = pytest.MonkeyPatch()
    monkey.setattr(dataset_cache, "download_file", boom)
    try:
        spec = DatasetSpec(key="big", urls=("https://example.com/big.tar",), size_gb=2.0)
        prefetch = cache.hydrate(spec, mode="prefetch", pin=False)
        assert prefetch.source == "skipped_low_disk"
        assert not (tmp_path / "cache" / "ready" / "big").exists()
        with pytest.raises(InsufficientDiskSpaceError, match="big"):
            cache.hydrate(spec, mode="hydrate")
    finally:
        monkey.undo()


# -- invariant 3: LRU eviction protections ---------------------------------


def ready_entry(cache: DatasetCache, key: str, last_used: float) -> None:
    payload = cache.ready_root / key
    payload.mkdir(parents=True, exist_ok=True)
    (payload / "blob.bin").write_bytes(b"x")
    metadata = {"key": key, "last_used_at": last_used, "fingerprint": f"fp-{key}"}
    cache._metadata_path(key).write_text(json.dumps(metadata))


def test_lru_eviction_order_and_protections(tmp_path: Path) -> None:
    cache = make_cache(
        tmp_path,
        local_map={"local_ds": tmp_path / "resident"},
        disk=FakeDisk(total=1 << 50, free=0),
        min_free_gb=1.0,
    )
    ready_entry(cache, "k_a", last_used=100.0)
    ready_entry(cache, "k_b", last_used=200.0)
    ready_entry(cache, "k_protected", last_used=50.0)
    ready_entry(cache, "k_locked", last_used=10.0)
    ready_entry(cache, "k_pinned", last_used=5.0)
    ready_entry(cache, "local_ds", last_used=1.0)
    (cache.pins_root / f"k_pinned.{os.getpid()}.pin").write_text(str(os.getpid()))
    (cache.pins_root / "k_dead.99999999.pin").write_text("99999999")
    lock_handle = open(cache.locks_root / "k_locked.lock", "a+")
    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
    try:
        cache._disk_usage_fn = FakeDisk(total=100 * GiB, free=0)
        evicted = cache.evict_lru(0, protected_keys={"k_protected"})
    finally:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()
    assert sorted(evicted) == ["k_a", "k_b"]
    for survivor in ("k_protected", "k_locked", "k_pinned", "local_ds"):
        assert (cache.ready_root / survivor).is_dir()
    assert cache.cleanup_stale_pins() == 1
    assert not (cache.pins_root / "k_dead.99999999.pin").exists()
    assert (cache.pins_root / f"k_pinned.{os.getpid()}.pin").exists()


def test_stale_staging_cleanup(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    stale = cache.staging_root / "old.ds"
    stale.mkdir()
    os.utime(stale, (0, 0))
    fresh = cache.staging_root / "new.ds"
    fresh.mkdir()
    assert cache.cleanup_stale_staging() == 1
    assert not stale.exists()
    assert fresh.exists()


# -- invariant 4: archives, slip defense, staging hygiene -------------------


def test_download_extracts_and_leaves_no_archives(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    archive = make_tar(tmp_path, "ds4.tar.gz", [("ds4/weights.bin", b"w" * 100)])
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
    spec = DatasetSpec(key="ds4", urls=("https://example.com/ds4.tar.gz",))
    result = cache.hydrate(spec)
    assert result.source == "downloaded"
    assert result.bytes_downloaded > 0
    extracted = tmp_path / "cache" / "ready" / "ds4" / "ds4" / "weights.bin"
    assert extracted.read_bytes() == b"w" * 100
    assert list((tmp_path / "cache").rglob("*.tar.gz")) == []
    assert list((tmp_path / "cache" / "staging").iterdir()) == []
    metadata = json.loads(cache._metadata_path("ds4").read_text())
    assert "Signature" not in metadata["urls"][0]


def test_extraction_error_removes_staging_and_never_promotes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cache = make_cache(tmp_path)
    archive = make_zip(tmp_path, "evil.zip", [("../escape.txt", b"evil")])
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
    spec = DatasetSpec(key="evil", urls=("https://example.com/evil.zip",))
    with pytest.raises(DatasetCacheError, match="escapes"):
        cache.hydrate(spec)
    assert not (tmp_path / "cache" / "ready" / "evil").exists()
    assert list((tmp_path / "cache" / "staging").iterdir()) == []
    assert list((tmp_path / "cache").rglob("*.zip")) == []


def test_tar_slip_and_zip_slip_members_are_rejected(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    outside = tmp_path / "outside.txt"
    cases = [
        (
            "https://example.com/t.tar.gz",
            make_tar(tmp_path, "traversal.tar.gz", [("../traversal.txt", b"x")]),
            "escapes",
        ),
        (
            "https://example.com/a.tar",
            make_tar(tmp_path, "absolute.tar", [("/etc/absolute.txt", b"x")]),
            "absolute",
        ),
        ("https://example.com/z.zip", make_zip(tmp_path, "z.zip", [("../z.txt", b"x")]), "escapes"),
    ]
    for url, archive, needle in cases:
        monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
        spec = DatasetSpec(key="slippy", urls=(url,))
        with pytest.raises(DatasetCacheError, match=needle):
            cache.hydrate(spec)
        assert not outside.exists()
        assert not (tmp_path / "cache" / "ready" / "slippy").exists()
        assert list((tmp_path / "cache" / "staging").iterdir()) == []


def test_escaping_tar_symlink_member_rejected(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    archive = tmp_path / "link.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../../outside.txt"
        bundle.addfile(info)
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
    spec = DatasetSpec(key="linsky", urls=("https://example.com/link.tar.gz",))
    with pytest.raises(DatasetCacheError, match="escapes"):
        cache.hydrate(spec)
    assert not (tmp_path / "cache" / "ready" / "linsky").exists()
    assert list((tmp_path / "cache" / "staging").iterdir()) == []


def test_escaping_zip_symlink_member_rejected(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    archive = tmp_path / "zipsymlink.zip"
    info = zipfile.ZipInfo("zlink")
    info.external_attr = (0o120777 << 16) | 0o600
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(info, "../../../escaped.zip")
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
    spec = DatasetSpec(key="zslippy", urls=("https://example.com/zipsymlink.zip",))
    with pytest.raises(DatasetCacheError, match="escapes"):
        cache.hydrate(spec)
    assert not (tmp_path / "cache" / "ready" / "zslippy").exists()


def test_strip_components_flattens_leading_path(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    archive = make_tar(
        tmp_path,
        "strip.tar.gz",
        [("top/middle/inner/weights.bin", b"strip-me")],
    )
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
    spec = DatasetSpec(
        key="stripped",
        urls=("https://example.com/strip.tar.gz",),
        strip_components=2,
    )
    cache.hydrate(spec)
    extracted = tmp_path / "cache" / "ready" / "stripped" / "inner" / "weights.bin"
    assert extracted.read_bytes() == b"strip-me"


def test_file_format_keeps_the_url_basename(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    blob = tmp_path / "weights.bin"
    blob.write_bytes(b"plain-payload")
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(blob))
    spec = DatasetSpec(key="plain", urls=("https://example.com/weights.bin",), format="file")
    cache.hydrate(spec)
    stored = tmp_path / "cache" / "ready" / "plain" / "weights.bin"
    assert stored.read_bytes() == b"plain-payload"


# -- presigned normalization end-to-end ------------------------------------


def test_refreshed_presigned_url_hits_cache_with_zero_download(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cache = make_cache(tmp_path)
    archive = make_tar(tmp_path, "corpus.tar.gz", [("corpus/data.bin", b"corpus")])
    calls: list[str] = []

    def download(url: str, dest_path: object, **_kwargs: object) -> int:
        calls.append(url)
        return serving_download(archive)(url, dest_path)

    monkeypatch.setattr(dataset_cache, "download_file", download)
    first = DatasetSpec(
        key="corpus",
        urls=("https://bucket.example.com/corpus.tar.gz?X-Amz-Signature=aaa",),
    )
    second = DatasetSpec(
        key="corpus",
        urls=("https://bucket.example.com/corpus.tar.gz?X-Amz-Signature=bbb",),
    )
    assert cache.hydrate(first).source == "downloaded"
    assert cache.hydrate(second).source == "cache_hit"
    assert len(calls) == 1
    metadata = cache._metadata_path("corpus").read_text()
    assert "X-Amz-Signature" not in metadata


def test_concurrent_hydrate_coalesces_into_one_download(tmp_path: Path, monkeypatch) -> None:
    cache = make_cache(tmp_path)
    archive = make_tar(tmp_path, "race.tar.gz", [("race/data.bin", b"race")])
    calls: list[str] = []
    gate = threading.Event()

    def slow_download(url: str, dest_path: object, **_kwargs: object) -> int:
        calls.append(url)
        gate.set()
        return serving_download(archive)(url, dest_path)

    monkeypatch.setattr(dataset_cache, "download_file", slow_download)
    results: list[object] = []

    def worker() -> None:
        spec = DatasetSpec(key="race", urls=("https://example.com/race.tar.gz",))
        results.append(cache.hydrate(spec))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(calls) == 1
    assert sorted(result.source for result in results) == ["cache_hit", "downloaded"]


def test_non_writable_mount_root_falls_back(tmp_path: Path, monkeypatch) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("this is a file, not a directory")
    cache = make_cache(tmp_path, mount_root=blocked)
    assert cache.mount_root == tmp_path / "cache" / "mounts"
    forbid_downloads(monkeypatch)
    local = tmp_path / "resident"
    local.mkdir()
    (local / "weights.bin").write_bytes(b"weights")
    cache.local_map = {"ds": local}
    spec = DatasetSpec(key="ds", urls=("https://example.com/ds.tar",))
    result = cache.hydrate(spec)
    assert result.mount_path == tmp_path / "cache" / "mounts" / "ds"
    assert result.mount_path.is_symlink()


# -- HTTP servers -----------------------------------------------------------


class _RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_HEAD(self) -> None:  # noqa: N802
        self.server.head_hits += 1  # type: ignore[attr-defined]
        self.server.hits += 1  # type: ignore[attr-defined]
        self.send_error(403)

    def do_GET(self) -> None:  # noqa: N802
        server = self.server
        server.hits += 1  # type: ignore[attr-defined]
        if getattr(server, "fail_first", 0) > 0:
            server.fail_first -= 1  # type: ignore[attr-defined]
            self.send_error(503)
            return
        payload: bytes = server.payload  # type: ignore[attr-defined]
        honor: bool = server.honor_range  # type: ignore[attr-defined]
        range_header = self.headers.get("Range")
        if honor and range_header and range_header.startswith("bytes="):
            self.server.range_hits += 1  # type: ignore[attr-defined]
            first, last = range_header.split("=", 1)[1].split("-", 1)
            start = int(first or 0)
            end = int(last) if last else len(payload) - 1
            body = payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.server.full_hits += 1  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args: object) -> None:
        pass


@pytest.fixture
def http_server() -> Iterator[Any]:
    made: list[ThreadingHTTPServer] = []

    def serve(
        payload: bytes,
        *,
        honor_range: bool = True,
        fail_first: int = 0,
    ) -> ThreadingHTTPServer:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        server.payload = payload  # type: ignore[attr-defined]
        server.honor_range = honor_range  # type: ignore[attr-defined]
        server.head_hits = 0  # type: ignore[attr-defined]
        server.range_hits = 0  # type: ignore[attr-defined]
        server.full_hits = 0  # type: ignore[attr-defined]
        server.hits = 0  # type: ignore[attr-defined]
        server.fail_first = fail_first  # type: ignore[attr-defined]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        made.append(server)
        return server

    yield serve
    for server in made:
        server.shutdown()
        server.server_close()


def test_parallel_range_download_with_head_forbidden(tmp_path: Path, http_server) -> None:
    payload = os.urandom(12 * 1024 * 1024)
    server = http_server(payload, honor_range=True)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}/big.bin"
    cache = make_cache(tmp_path, connections=4)
    spec = DatasetSpec(
        key="big",
        urls=(url,),
        format="file",
        sha256=(hashlib.sha256(payload).hexdigest(),),
    )
    assert cache.hydrate(spec).source == "downloaded"
    downloaded = (tmp_path / "cache" / "ready" / "big" / "big.bin").read_bytes()
    assert hashlib.sha256(downloaded).hexdigest() == hashlib.sha256(payload).hexdigest()
    assert server.head_hits == 0  # the probe used GET + Range, never HEAD
    assert server.range_hits >= 2  # probe plus parallel range fetches


def test_non_range_server_streams_the_200_body(tmp_path: Path, http_server) -> None:
    payload = os.urandom(1024 * 1024)
    server = http_server(payload, honor_range=False)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}/small.bin"
    cache = make_cache(tmp_path, connections=4)
    spec = DatasetSpec(key="small", urls=(url,), format="file")
    assert cache.hydrate(spec).source == "downloaded"
    got = (tmp_path / "cache" / "ready" / "small" / "small.bin").read_bytes()
    assert got == payload
    assert server.full_hits == 1  # the probe body itself was reused


def test_sha256_mismatch_fails_without_promotion(tmp_path: Path, http_server) -> None:
    server = http_server(b"actual-bytes", honor_range=False)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}/mismatch.bin"
    cache = make_cache(tmp_path)
    spec = DatasetSpec(key="mismatch", urls=(url,), format="file", sha256=("0" * 64,))
    with pytest.raises(DatasetCacheError, match="sha256 mismatch"):
        cache.hydrate(spec)
    assert not (tmp_path / "cache" / "ready" / "mismatch").exists()
    assert list((tmp_path / "cache" / "staging").iterdir()) == []


def test_aria2c_is_invoked_with_parallel_flags(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake_run(command, **_kwargs: object):
        seen["command"] = command
        dest = Path(command[command.index("-d") + 1]) / command[command.index("-o") + 1]
        dest.write_bytes(b"aria2-payload")
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(dataset_cache.shutil, "which", lambda _name: "/usr/bin/aria2c")
    monkeypatch.setattr(dataset_cache.subprocess, "run", fake_run)
    url = "https://example.com/dataset.tar.gz?X-Amz-Signature=secret"
    size = dataset_cache.download_file(url, tmp_path / "out" / "ds.tar.gz")
    assert size == len(b"aria2-payload")
    command: list[str] = seen["command"]  # type: ignore[assignment]
    assert command[0] == "/usr/bin/aria2c"
    assert command[command.index("-x") + 1] == "16"
    assert "--file-allocation=none" in command
    assert "--allow-overwrite=true" in command
    assert "--auto-file-renaming=false" in command

    def failing_run(_command, **_kwargs: object):
        return NS(returncode=1, stdout="", stderr="boom")

    monkeypatch.setattr(dataset_cache.subprocess, "run", failing_run)
    with pytest.raises(DatasetCacheError) as caught:
        dataset_cache.download_file(url, tmp_path / "out2" / "ds.tar.gz")
    message = str(caught.value)
    assert "X-Amz-Signature" not in message
    assert "dataset.tar.gz" in message


# -- task-side helpers ------------------------------------------------------


class FakeTask:
    def __init__(self) -> None:
        self.objects: dict[str, str] = {}

    def set_configuration_object(
        self,
        *,
        name: str,
        config_text: str,
        config_type: str = "",
    ) -> None:
        self.objects[name] = config_text

    def get_configuration_object(self, name: str) -> str | None:
        return self.objects.get(name)


def test_declare_and_read_task_datasets_roundtrip() -> None:
    task = FakeTask()
    declared = declare_datasets(
        task,
        {
            "corpus": {
                "url": "https://example.com/corpus.tar.gz",
                "size_gb": 2,
                "strip_components": 1,
            }
        },
    )
    assert set(declared) == {"corpus"}
    reread = read_task_datasets(task)
    assert reread["corpus"].strip_components == 1
    assert reread["corpus"].urls == ("https://example.com/corpus.tar.gz",)


def test_read_task_datasets_supports_api_client_shapes() -> None:
    yaml_text = "datasets:\n  ds:\n    url: https://example.com/ds.tar\n"
    list_style = NS(configuration=[NS(name="datasets", value=yaml_text)])
    assert read_task_datasets(list_style)["ds"].key == "ds"
    dict_style = NS(configuration={"datasets": {"value": yaml_text}})
    assert read_task_datasets(dict_style)["ds"].key == "ds"
    broken = NS(configuration=[NS(name="datasets", value="datasets: [broken")])
    assert read_task_datasets(broken) == {}
    assert read_task_datasets(None) == {}


def test_ensure_datasets_uses_env_and_returns_mount_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("CLEARML_DATA_LOCAL_MAP", f"resident={tmp_path / 'keep'}")
    monkeypatch.setenv("CLEARML_DATA_SEARCH_DIRS", f"{tmp_path / 'scratch'}{os.pathsep}/nowhere")
    resident = tmp_path / "keep" / "resident"
    resident.mkdir(parents=True)
    (resident / "weights.bin").write_bytes(b"weights")
    paths = ensure_datasets(
        specs={"resident": {"url": "https://example.com/resident.tar"}},
        cache_root=cache_root,
        mount_root=tmp_path / "data",
    )
    assert paths["resident"] == tmp_path / "data" / "resident"
    assert paths["resident"].is_symlink()
    forbid_downloads(monkeypatch)
    rotated = ensure_datasets(
        specs={"resident": {"url": "https://example.com/resident.tar?sig=rotated"}},
        cache_root=cache_root,
        mount_root=tmp_path / "data",
    )
    assert rotated["resident"] == paths["resident"]


def test_downloaded_entry_pin_honors_hydrate_flag(tmp_path: Path, monkeypatch) -> None:
    archive = make_tar(tmp_path, "nopin.tar.gz", [("nopin/data.bin", b"np")])
    cache = make_cache(tmp_path)
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
    spec = DatasetSpec(key="nopin", urls=("https://example.com/nopin.tar.gz",))
    assert cache.hydrate(spec, pin=False).source == "downloaded"
    # Background prefetch (pin=False) must never pin with its own PID.
    assert list(cache.pins_root.glob("*.pin")) == []

    second = make_cache(tmp_path / "second")
    monkeypatch.setattr(dataset_cache, "download_file", serving_download(archive))
    pinned = DatasetSpec(key="pinned", urls=("https://example.com/pinned.tar.gz",))
    assert second.hydrate(pinned, pin=True).source == "downloaded"
    assert (second.pins_root / f"pinned.{os.getpid()}.pin").exists()


def test_satisfied_delegates_and_cache_cap_evicts(tmp_path: Path) -> None:
    cache = make_cache(
        tmp_path,
        disk=FakeDisk(total=100 * GiB, free=90 * GiB),
        min_free_gb=1.0,
        max_cache_gb=0.001,  # ~1 MiB cap
    )
    for value in (0, 4096, 10**9):
        assert cache._satisfied(value) == (not cache._below_waterline(value))
    ready_entry(cache, "k_old", last_used=1.0)
    ready_entry(cache, "k_new", last_used=2.0)
    (cache.ready_root / "k_old" / "big.bin").write_bytes(b"x" * (600 * 1024))
    (cache.ready_root / "k_new" / "big.bin").write_bytes(b"x" * (600 * 1024))
    evicted = cache.evict_lru(0)
    assert evicted == ["k_old"]
    assert (cache.ready_root / "k_new").is_dir()


def test_low_disk_and_dry_run_results_point_at_cache_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    disk = FakeDisk(total=100 * GiB, free=int(9.5 * GiB))
    cache = make_cache(tmp_path, disk=disk, min_free_gb=25.0, min_free_pct=15.0)
    forbid_downloads(monkeypatch)
    spec = DatasetSpec(key="guarded", urls=("https://example.com/g.tar",), size_gb=2.0)
    skipped = cache.hydrate(spec, mode="prefetch", pin=False)
    assert skipped.source == "skipped_low_disk"
    assert skipped.path == cache.cache_root
    assert skipped.mount_path == tmp_path / "data" / "guarded"
    assert cache.cache_root.is_dir()
    dry = cache.hydrate(spec, dry_run=True)
    assert dry.source == "would_download"
    assert dry.path == cache.cache_root
    assert dry.mount_path == tmp_path / "data" / "guarded"


def test_empty_sha256_entry_is_rejected() -> None:
    with pytest.raises(DatasetValidationError, match="empty sha256"):
        DatasetSpec(
            key="ds",
            urls=("https://example.com/ds.tar",),
            sha256=("   ",),
        ).validate()


def test_mixed_multi_url_auto_formats_extract_per_url(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cache = make_cache(tmp_path)
    tar_part = make_tar(tmp_path, "a.tar.gz", [("multi/a.bin", b"from-tar")])
    zip_part = make_zip(tmp_path, "b.zip", [("multi/b.bin", b"from-zip")])
    assert (
        DatasetSpec(
            key="multi",
            urls=("https://example.com/a.tar.gz", "https://example.com/b.zip"),
        ).format_for_url(1)
        == "zip"
    )

    def download(url: str, dest_path: object, **_kwargs: object) -> int:
        blob = tar_part if url.endswith("a.tar.gz") else zip_part
        return write_archive(Path(str(dest_path)), blob)

    monkeypatch.setattr(dataset_cache, "download_file", download)
    spec = DatasetSpec(
        key="multi",
        urls=("https://example.com/a.tar.gz", "https://example.com/b.zip"),
    )
    result = cache.hydrate(spec, pin=False)
    assert result.source == "downloaded"
    payload = tmp_path / "cache" / "ready" / "multi"
    assert (payload / "multi" / "a.bin").read_bytes() == b"from-tar"
    assert (payload / "multi" / "b.bin").read_bytes() == b"from-zip"


def test_probe_retries_transient_server_error(tmp_path: Path, http_server) -> None:
    payload = b"retry-payload"
    server = http_server(payload, honor_range=False, fail_first=1)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}/retry.bin"
    size = dataset_cache.download_file(
        url,
        tmp_path / "retry.bin",
        use_aria2=False,
        retries=3,
        connections=1,
    )
    assert size == len(payload)
    assert server.hits == 2  # one 503, then the successful probe


def test_probe_failure_message_is_redacted(tmp_path: Path, http_server) -> None:
    server = http_server(b"x", honor_range=False, fail_first=99)
    url = f"http://{server.server_address[0]}:{server.server_address[1]}/secret.bin?sig=supersecret"
    with pytest.raises(DatasetCacheError, match="probe failed") as caught:
        dataset_cache.download_file(
            url,
            tmp_path / "out.bin",
            use_aria2=False,
            retries=2,
            connections=1,
        )
    message = str(caught.value)
    assert "supersecret" not in message
    assert "secret.bin" in message


def test_link_mount_failure_falls_back_to_target_and_rejects_hostless_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(DatasetValidationError):
        DatasetSpec(key="bad_host", urls=("https://",)).validate()

    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "a.txt").write_text("ok", encoding="utf-8")
    cache = DatasetCache(
        tmp_path / "cache",
        tmp_path / "mounts",
        local_map={"ds": existing},
    )

    def boom(_src: str, _dst: str) -> None:
        raise PermissionError("read-only fs")

    monkeypatch.setattr("os.symlink", boom)
    spec = DatasetSpec(
        key="ds",
        urls=("https://example.com/ds.tar.gz",),
        mount_path=str(tmp_path / "custom_mount" / "ds"),
    )
    res = cache.hydrate(spec, mode="hydrate", pin=False)
    assert res.source == "local_map"
    assert res.mount_path == existing.resolve()
