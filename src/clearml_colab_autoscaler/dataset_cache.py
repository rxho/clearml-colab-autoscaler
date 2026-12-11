"""Declarative dataset hydration for ephemeral and resident GPU workers.

Ephemeral Colab workers boot with an empty disk; resident workers already
hold datasets but often run tight on free space. This module serves both with
four safety invariants:

1. Zero-duplication reuse: ``local_map`` and ``local_search_dirs`` matches are
   symlinked into place with zero HTTP requests and zero disk copies, and LRU
   eviction never touches any path they reference.
2. A hard disk-waterline guard (``min_free_gb`` AND ``min_free_pct``) checks
   ``shutil.disk_usage`` before every download. Background prefetch skips
   cleanly; foreground hydration raises ``InsufficientDiskSpaceError`` instead
   of crashing training with ``ENOSPC``.
3. Safe LRU eviction skips live-pinned processes, actively held locks, and
   protected keys; dead-PID pin files are cleaned automatically.
4. Archives are downloaded into ``staging/``, extracted with tar-slip /
   zip-slip defenses, deleted immediately after extraction, and only then
   atomically promoted into ``ready/``. Presigned query strings never leak
   into logs or ``.ready.json`` metadata.
"""

from __future__ import annotations

import atexit
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .redact import redact as _redact_text

logger = logging.getLogger("clearml_colab_autoscaler.dataset_cache")

GiB = 1024**3
_DATASET_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ARCHIVE_FORMATS = {"tar", "tar.gz", "tgz", "tar.bz2", "tar.xz", "zip"}
_ALL_FORMATS = _ARCHIVE_FORMATS | {"file", "auto"}
_AUTO_EXTENSIONS = (
    (".tar.gz", "tar.gz"),
    (".tgz", "tgz"),
    (".tar.bz2", "tar.bz2"),
    (".tar.xz", "tar.xz"),
    (".tar", "tar"),
    (".zip", "zip"),
)
_MIN_PARALLEL_BYTES = 8 * 1024 * 1024
_STAGING_MAX_AGE_SECONDS = 3600.0


class DatasetCacheError(RuntimeError):
    """A dataset download, extraction, or promotion failed."""


class InsufficientDiskSpaceError(DatasetCacheError):
    """The disk-waterline guard refused a foreground download."""


class DatasetValidationError(ValueError):
    """A dataset spec is malformed or unsafe."""


@dataclass(frozen=True)
class DatasetSpec:
    """One declarative dataset entry from a task's ``datasets`` config."""

    key: str
    urls: tuple[str, ...]
    format: str = "auto"
    sha256: tuple[str, ...] = ()
    size_gb: float = 0.0
    strip_components: int = 0
    mount_path: str = ""

    def validate(self) -> None:
        if not _DATASET_KEY_RE.match(self.key or ""):
            raise DatasetValidationError(f"invalid dataset key {self.key!r}")
        if not self.urls:
            raise DatasetValidationError(f"dataset {self.key} declares no urls")
        for url in self.urls:
            raw_url = str(url)
            if not raw_url.lower().startswith(("http://", "https://")) or not (
                urllib.parse.urlsplit(raw_url).hostname
            ):
                raise DatasetValidationError(
                    f"dataset {self.key} only allows http(s) urls with a host, "
                    f"got {redact_url(raw_url)}"
                )
        for digest in self.sha256:
            if not str(digest).strip():
                raise DatasetValidationError(
                    f"dataset {self.key} has an empty sha256 entry"
                )
        if self.format not in _ALL_FORMATS:
            raise DatasetValidationError(
                f"dataset {self.key} has unknown format {self.format!r}"
            )
        if self.strip_components < 0:
            raise DatasetValidationError(
                f"dataset {self.key} strip_components must be >= 0"
            )
        if self.size_gb < 0:
            raise DatasetValidationError(f"dataset {self.key} size_gb must be >= 0")
        if self.sha256 and len(self.sha256) not in (1, len(self.urls)):
            raise DatasetValidationError(
                f"dataset {self.key} sha256 entries must be 1 or match the url count"
            )

    @property
    def estimated_bytes(self) -> int:
        return int(max(0.0, self.size_gb) * GiB)

    def format_for_url(self, index: int) -> str:
        """Derive the archive format for one URL (auto inspects that URL)."""
        if self.format != "auto":
            return self.format
        path = urllib.parse.urlsplit(self.urls[index]).path.lower()
        for extension, name in _AUTO_EXTENSIONS:
            if path.endswith(extension):
                return name
        return "file"

    def resolved_format(self) -> str:
        return self.format_for_url(0)

    def fingerprint(self) -> str:
        """Stable id that ignores refreshed presigned query strings."""
        if self.sha256:
            basis = "|".join(digest.lower() for digest in self.sha256)
        else:
            basis = "|".join(normalize_url_for_fingerprint(url) for url in self.urls)
        payload = f"{basis}|{self.format}|{self.strip_components}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HydrationResult:
    """Outcome of one ``hydrate`` call."""

    key: str
    path: Path
    mount_path: Path
    source: str
    bytes_downloaded: int = 0


def _split_url(url: str) -> tuple[str, str, str]:
    parts = urllib.parse.urlsplit(str(url))
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    return parts.scheme.lower(), netloc, parts.path or "/"


def redact_url(url: str) -> str:
    """Strip userinfo, query strings, and fragments before any log output."""
    scheme, netloc, path = _split_url(url)
    return f"{scheme}://{netloc}{path}"


def normalize_url_for_fingerprint(url: str) -> str:
    """Presigned-URL-stable identity: scheme, cred-free netloc, and path."""
    return redact_url(url)


def parse_dataset_specs(raw: Any) -> dict[str, DatasetSpec]:
    """Parse a YAML/JSON string or mapping into validated specs."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, str):
        try:
            raw = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise DatasetValidationError(f"invalid datasets configuration: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise DatasetValidationError("datasets configuration must be a mapping")
    entries = raw.get("datasets") if isinstance(raw.get("datasets"), Mapping) else raw
    specs: dict[str, DatasetSpec] = {}
    for key, value in entries.items():
        name = str(key)
        if not isinstance(value, Mapping) or not ("url" in value or "urls" in value):
            raise DatasetValidationError(
                f"dataset {name} must map to an object with url or urls"
            )
        urls_value = value.get("urls")
        if urls_value is None:
            urls_value = [value.get("url")]
        if isinstance(urls_value, str):
            urls_value = [urls_value]
        urls = tuple(
            str(url).strip() for url in urls_value if str(url or "").strip()
        )
        sha = value.get("sha256") or ()
        if isinstance(sha, str):
            sha = (sha.strip(),) if sha.strip() else ()
        elif isinstance(sha, (list, tuple)):
            sha = tuple(str(digest).strip() for digest in sha if str(digest).strip())
        spec = DatasetSpec(
            key=name,
            urls=urls,
            format=str(value.get("format") or "auto"),
            sha256=sha,
            size_gb=float(value.get("size_gb") or 0.0),
            strip_components=int(value.get("strip_components") or 0),
            mount_path=str(value.get("mount_path") or ""),
        )
        spec.validate()
        specs[name] = spec
    return specs


def parse_local_map_env(raw: str | None) -> dict[str, Path]:
    """Parse ``CLEARML_DATA_LOCAL_MAP``: JSON object or ``k=/path,k2=/path2``."""
    if not raw or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"invalid local map JSON: {exc}") from exc
        return {str(key): Path(str(path)) for key, path in dict(parsed).items()}
    mapping: dict[str, Path] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        key, separator, path = part.partition("=")
        if not separator or not key.strip() or not path.strip():
            raise DatasetValidationError(f"invalid local map entry {part!r}")
        mapping[key.strip()] = Path(path.strip())
    return mapping


def parse_search_dirs_env(raw: str | None) -> list[Path]:
    """Parse ``CLEARML_DATA_SEARCH_DIRS`` split on ``os.pathsep``."""
    if not raw or not raw.strip():
        return []
    return [Path(part.strip()) for part in raw.split(os.pathsep) if part.strip()]


def _parse_content_range_total(header: str) -> int:
    if "/" in header:
        tail = header.rsplit("/", 1)[1].strip()
        if tail.isdigit():
            return int(tail)
    return 0


def _split_ranges(total: int, parts: int) -> list[tuple[int, int]]:
    chunks = min(max(1, parts), max(1, total))
    size = max(1, total // chunks)
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < total:
        end = min(total - 1, start + size - 1)
        ranges.append((start, end))
        start = end + 1
    return ranges


def download_file(
    url: str,
    dest_path: str | Path,
    *,
    connections: int = 16,
    timeout: float = 60.0,
    use_aria2: bool = True,
    retries: int = 3,
    chunk_size: int = 4 * 1024 * 1024,
) -> int:
    """Download ``url`` to ``dest_path`` and return the byte count."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if use_aria2:
        aria2c = shutil.which("aria2c")
        if aria2c:
            return _download_with_aria2c(
                aria2c,
                url,
                dest,
                connections=connections,
                timeout=timeout,
                retries=retries,
            )
    return _download_with_urllib(
        url,
        dest,
        connections=connections,
        timeout=timeout,
        retries=retries,
        chunk_size=chunk_size,
    )


def _download_with_aria2c(
    aria2c: str,
    url: str,
    dest: Path,
    *,
    connections: int,
    timeout: float,
    retries: int,
) -> int:
    command = [
        aria2c,
        "-x",
        str(max(1, connections)),
        "-s",
        str(max(1, connections)),
        "-k",
        "4M",
        "--file-allocation=none",
        "--allow-overwrite=true",
        "--auto-file-renaming=false",
        f"--max-tries={max(1, retries)}",
        "--retry-wait=2",
        f"--connect-timeout={int(timeout)}",
        f"--timeout={int(timeout)}",
        "--summary-interval=0",
        "--console-log-level=warn",
        "-d",
        str(dest.parent),
        "-o",
        dest.name,
        url,
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0 or not dest.is_file():
        output = (result.stderr or result.stdout or "").strip()[:400]
        raise DatasetCacheError(
            f"aria2c download failed for {redact_url(url)}: {output or result.returncode}"
        )
    return dest.stat().st_size


def _stream_to_file(response: Any, dest: Path, chunk_size: int) -> int:
    written = 0
    with open(dest, "wb") as handle:
        while True:
            block = response.read(chunk_size)
            if not block:
                break
            handle.write(block)
            written += len(block)
    return written


def _download_with_urllib(
    url: str,
    dest: Path,
    *,
    connections: int,
    timeout: float,
    retries: int,
    chunk_size: int,
) -> int:
    # Probe with GET + Range, never HEAD: presigned GET urls often 403 on HEAD.
    response = None
    last: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
            response = urllib.request.urlopen(request, timeout=timeout)
            break
        except (urllib.error.URLError, OSError) as exc:
            response = None
            last = exc
            time.sleep(min(2.0, 0.5 * (attempt + 1)))
    if response is None:
        raise DatasetCacheError(
            f"download probe failed for {redact_url(url)}: {_redact_text(str(last))}"
        )
    with response:
        status = int(getattr(response, "status", 0) or 0)
        if status != 206:
            # Server ignored Range: reuse this 200 body without a second call.
            return _stream_to_file(response, dest, chunk_size)
        total = _parse_content_range_total(response.headers.get("Content-Range") or "")
    if total >= _MIN_PARALLEL_BYTES and max(1, connections) > 1:
        return _parallel_range_download(
            url,
            dest,
            total=total,
            connections=connections,
            timeout=timeout,
            retries=retries,
            chunk_size=chunk_size,
        )
    return _download_whole(url, dest, timeout=timeout, retries=retries, chunk_size=chunk_size)


def _download_whole(
    url: str,
    dest: Path,
    *,
    timeout: float,
    retries: int,
    chunk_size: int,
) -> int:
    last: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            request = urllib.request.Request(url)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return _stream_to_file(response, dest, chunk_size)
        except (urllib.error.URLError, OSError) as exc:
            last = exc
            time.sleep(min(2.0, 0.5 * (attempt + 1)))
    raise DatasetCacheError(f"download failed for {redact_url(url)}: {_redact_text(str(last))}")


def _parallel_range_download(
    url: str,
    dest: Path,
    *,
    total: int,
    connections: int,
    timeout: float,
    retries: int,
    chunk_size: int,
) -> int:
    workers = min(max(2, connections), 32)
    ranges = _split_ranges(total, workers)
    with open(dest, "wb") as handle:
        handle.truncate(total)

    def fetch(bound: tuple[int, int]) -> int:
        start, end = bound
        attempt = 0
        while True:
            try:
                request = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status = int(getattr(response, "status", 0) or 0)
                    if status != 206:
                        raise DatasetCacheError(
                            f"server ignored range request for {redact_url(url)}"
                        )
                    with open(dest, "r+b") as handle:
                        handle.seek(start)
                        remaining = end - start + 1
                        while remaining > 0:
                            block = response.read(min(chunk_size, remaining))
                            if not block:
                                raise DatasetCacheError(
                                    f"short range read for {redact_url(url)}"
                                )
                            handle.write(block)
                            remaining -= len(block)
                return end - start + 1
            except (urllib.error.URLError, DatasetCacheError, OSError) as exc:
                attempt += 1
                if attempt >= max(1, retries):
                    raise DatasetCacheError(
                        f"range download failed for {redact_url(url)}: "
                        f"{_redact_text(str(exc))}"
                    ) from exc
                time.sleep(min(2.0, 0.5 * attempt))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return int(sum(pool.map(fetch, ranges)))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_member_path(name: str) -> None:
    normalized = str(name).replace("\\", "/")
    if not normalized:
        raise DatasetCacheError("archive member has an empty name")
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        raise DatasetCacheError(f"archive member uses an absolute path: {name!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise DatasetCacheError(f"archive member escapes the target: {name!r}")


def _validate_link_target(name: str, linkname: str, unpack_dir: Path) -> None:
    target = str(linkname or "")
    if not target:
        return
    if target.startswith("/") or (len(target) > 1 and target[1] == ":"):
        raise DatasetCacheError(f"archive link {name!r} points outside via {target!r}")
    base = Path(str(name).replace("\\", "/")).parent
    resolved = (unpack_dir / base / target).resolve()
    if not resolved.is_relative_to(unpack_dir.resolve()):
        raise DatasetCacheError(f"archive link {name!r} escapes the unpack directory")


def _extract_archive(archive: Path, unpack_dir: Path, fmt: str, strip: int) -> None:
    unpack_dir.mkdir(parents=True, exist_ok=True)
    if fmt == "zip":
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                _validate_member_path(info.filename)
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    with bundle.open(info) as member:
                        linkname = member.read().decode("utf-8", "replace")
                    _validate_link_target(info.filename, linkname, unpack_dir)
            for info in bundle.infolist():
                _extract_zip_member(bundle, info, unpack_dir, strip)
        return
    with tarfile.open(archive, "r:*") as bundle:
        members = bundle.getmembers()
        for member in members:
            _validate_member_path(member.name)
            if member.issym() or member.islnk():
                _validate_link_target(member.name, member.linkname, unpack_dir)
        if strip:
            adjusted = []
            for member in members:
                parts = [part for part in member.name.split("/") if part]
                if len(parts) <= strip:
                    continue
                member.name = "/".join(parts[strip:])
                if member.name:
                    adjusted.append(member)
            members = adjusted
        bundle.extractall(unpack_dir, members=members, filter="data")


def _extract_zip_member(
    bundle: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    unpack_dir: Path,
    strip: int,
) -> None:
    parts = [
        part
        for part in info.filename.replace("\\", "/").split("/")
        if part not in ("", ".")
    ]
    if info.is_dir() or info.filename.endswith("/"):
        return
    if len(parts) <= strip:
        return
    target = unpack_dir.joinpath(*parts[strip:])
    target.parent.mkdir(parents=True, exist_ok=True)
    with bundle.open(info) as source, open(target, "wb") as handle:
        shutil.copyfileobj(source, handle)


class DatasetCache:
    """Managed download cache with zero-duplication reuse and a disk guard."""

    def __init__(
        self,
        cache_root: str | Path,
        mount_root: str | Path | None = None,
        *,
        local_map: Mapping[str, str | Path] | None = None,
        local_search_dirs: list[str | Path] | None = None,
        min_free_gb: float = 5.0,
        min_free_pct: float = 5.0,
        max_cache_gb: float = 0.0,
        connections: int = 16,
        use_aria2: bool = True,
        disk_usage_fn: Any = shutil.disk_usage,
        clock: Any = time.time,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.ready_root = self.cache_root / "ready"
        self.staging_root = self.cache_root / "staging"
        self.locks_root = self.cache_root / "locks"
        self.pins_root = self.cache_root / "pins"
        for directory in (self.ready_root, self.staging_root, self.locks_root, self.pins_root):
            directory.mkdir(parents=True, exist_ok=True)
        self.mount_root = self._resolve_mount_root(mount_root)
        # Our own pins are process-local scratch; never leak them past exit.
        atexit.register(self.release_pins)
        self.local_map = {
            str(key): Path(str(path)) for key, path in dict(local_map or {}).items()
        }
        self.local_search_dirs = [Path(str(path)) for path in list(local_search_dirs or [])]
        self.min_free_gb = float(min_free_gb)
        self.min_free_pct = float(min_free_pct)
        self.max_cache_gb = float(max_cache_gb)
        self.connections = max(1, int(connections))
        self.use_aria2 = bool(use_aria2)
        self._disk_usage_fn = disk_usage_fn
        self._clock = clock

    def _resolve_mount_root(self, mount_root: str | Path | None) -> Path:
        candidate = Path(mount_root) if mount_root else self.cache_root / "mounts"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / f".write_probe_{os.getpid()}"
            probe.touch()
            probe.unlink()
            return candidate
        except (PermissionError, OSError) as exc:
            fallback = self.cache_root / "mounts"
            fallback.mkdir(parents=True, exist_ok=True)
            logger.warning(
                "mount root %s is not writable (%s); falling back to %s",
                candidate,
                exc,
                fallback,
            )
            return fallback

    # -- lookup priority --------------------------------------------------

    def mount_path_for(self, spec: DatasetSpec) -> Path:
        if spec.mount_path:
            return Path(spec.mount_path)
        return self.mount_root / spec.key

    def _path_has_content(self, path: Path) -> bool:
        try:
            if path.is_symlink() or path.is_file():
                return path.exists() and path.stat().st_size >= 0
            if path.is_dir():
                return any(path.iterdir())
        except OSError:
            return False
        return False

    def _search_dir_hit(self, key: str) -> Path | None:
        for directory in self.local_search_dirs:
            candidate = directory / key
            if self._path_has_content(candidate):
                return candidate
        return None

    def _link_mount(self, mount_path: Path, target: Path) -> Path:
        target = Path(os.path.abspath(target))
        try:
            mount_path.parent.mkdir(parents=True, exist_ok=True)
            if mount_path.is_symlink():
                if os.readlink(mount_path) == str(target):
                    return mount_path
                mount_path.unlink()
            elif mount_path.exists():
                return mount_path  # never clobber an existing real path
            os.symlink(str(target), str(mount_path))
        except (PermissionError, OSError) as exc:
            logger.warning(
                "could not create mount link %s -> %s: %s",
                mount_path,
                target,
                exc,
            )
            return target
        return mount_path

    def _metadata_path(self, key: str) -> Path:
        return self.ready_root / f"{key}.ready.json"

    def _cache_hit(self, spec: DatasetSpec) -> bool:
        payload = self.ready_root / spec.key
        metadata_path = self._metadata_path(spec.key)
        if not payload.is_dir() or not metadata_path.is_file():
            return False
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return metadata.get("fingerprint") == spec.fingerprint()

    def _touch_last_used(self, key: str) -> None:
        metadata_path = self._metadata_path(key)
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["last_used_at"] = self._clock()
            self._atomic_write_json(metadata_path, metadata)
        except (OSError, json.JSONDecodeError):
            pass

    def _atomic_write_json(self, path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def _pin(self, key: str, pin: bool, dry_run: bool) -> None:
        if not pin or dry_run:
            return
        path = self.pins_root / f"{key}.{os.getpid()}.pin"
        if not path.exists():
            path.write_text(str(os.getpid()), encoding="utf-8")

    # -- public API -------------------------------------------------------

    def hydrate(
        self,
        spec: DatasetSpec,
        *,
        mode: str = "hydrate",
        pin: bool = True,
        protected_keys: set[str] | None = None,
        dry_run: bool = False,
    ) -> HydrationResult:
        spec.validate()
        mount_path = self.mount_path_for(spec)
        mapped = self.local_map.get(spec.key)
        if mapped and self._path_has_content(mapped):
            effective = self._link_mount(mount_path, mapped)
            return HydrationResult(spec.key, mapped, effective, "local_map")
        found = self._search_dir_hit(spec.key)
        if found is not None:
            effective = self._link_mount(mount_path, found)
            return HydrationResult(spec.key, found, effective, "search_dir")
        if self._cache_hit(spec):
            self._touch_last_used(spec.key)
            payload = self.ready_root / spec.key
            effective = self._link_mount(mount_path, payload)
            self._pin(spec.key, pin, dry_run)
            return HydrationResult(spec.key, payload, effective, "cache_hit")
        if dry_run:
            # No download planned: report the real, readable cache root as path.
            return HydrationResult(spec.key, self.cache_root, mount_path, "would_download")
        lock_path = self.locks_root / f"{spec.key}.lock"
        with open(lock_path, "a+") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                if self._cache_hit(spec):  # coalesced with a concurrent prefetch
                    self._touch_last_used(spec.key)
                    payload = self.ready_root / spec.key
                    effective = self._link_mount(mount_path, payload)
                    self._pin(spec.key, pin, dry_run)
                    return HydrationResult(spec.key, payload, effective, "cache_hit")
                return self._download_and_promote(
                    spec,
                    mount_path,
                    mode,
                    protected_keys,
                    pin=pin,
                    dry_run=dry_run,
                )
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def hydrate_all(
        self,
        specs: Mapping[str, DatasetSpec],
        *,
        mode: str = "hydrate",
        pin: bool = True,
        protected_keys: set[str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, HydrationResult]:
        return {
            key: self.hydrate(
                spec,
                mode=mode,
                pin=pin,
                protected_keys=protected_keys,
                dry_run=dry_run,
            )
            for key, spec in specs.items()
        }

    # -- download ---------------------------------------------------------

    def _disk_floor_bytes(self) -> int:
        usage = self._disk_usage_fn(self.cache_root)
        return int(max(self.min_free_gb * GiB, usage.total * (self.min_free_pct / 100.0)))

    def _ready_cache_bytes(self) -> int:
        total = 0
        for path in self.ready_root.rglob("*"):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except OSError:
                continue
        return total

    def _below_waterline(self, estimated: int) -> bool:
        try:
            usage = self._disk_usage_fn(self.cache_root)
        except OSError:
            usage = None
        if usage is not None and usage.free < self._disk_floor_bytes() + max(0, estimated):
            return True
        if self.max_cache_gb > 0 and self._ready_cache_bytes() + max(0, estimated) > (
            self.max_cache_gb * GiB
        ):
            return True
        return False

    def _ensure_disk_headroom(
        self,
        estimated: int,
        mode: str,
        protected_keys: set[str] | None,
    ) -> bool:
        if not self._below_waterline(estimated):
            return True
        self.evict_lru(estimated, protected_keys=protected_keys)
        self.cleanup_stale_staging()
        return not self._below_waterline(estimated)

    def _download_and_promote(
        self,
        spec: DatasetSpec,
        mount_path: Path,
        mode: str,
        protected_keys: set[str] | None,
        *,
        pin: bool = True,
        dry_run: bool = False,
    ) -> HydrationResult:
        estimated = spec.estimated_bytes
        if not self._ensure_disk_headroom(estimated, mode, protected_keys):
            usage = self._disk_usage_fn(self.cache_root)
            free_gb = usage.free / GiB
            free_pct = usage.free / usage.total * 100.0 if usage.total else 0.0
            required_gb = (self._disk_floor_bytes() + estimated) / GiB
            if mode == "prefetch":
                logger.info(
                    "SKIP_PREFETCH_LOW_DISK free=%.2fGB free_pct=%.1f required=%.2fGB key=%s",
                    free_gb,
                    free_pct,
                    required_gb,
                    spec.key,
                )
                # The guard refused the download; point at the real cache root
                # instead of a mount path that will never exist for this run.
                return HydrationResult(spec.key, self.cache_root, mount_path, "skipped_low_disk")
            raise InsufficientDiskSpaceError(
                f"dataset {spec.key} needs {required_gb:.2f}GB but only {free_gb:.2f}GB "
                f"({free_pct:.1f}%) is free; refusing to download instead of ENOSPC"
            )
        staging = Path(tempfile.mkdtemp(prefix=f"{spec.key}.", dir=self.staging_root))
        try:
            download_dir = staging / "download"
            unpack_dir = staging / "unpack"
            download_dir.mkdir()
            unpack_dir.mkdir()
            downloaded = 0
            names: list[str] = []
            for index, url in enumerate(spec.urls):
                # Multi-url specs may mix archive types; derive per URL.
                fmt = spec.format_for_url(index)
                base_name = Path(urllib.parse.urlsplit(url).path).name
                name = base_name or f"part{index:02d}.bin"
                if name in names:
                    name = f"{index:02d}-{name}"
                names.append(name)
                target = download_dir / name
                downloaded += download_file(
                    url,
                    target,
                    connections=self.connections,
                    use_aria2=self.use_aria2,
                )
                if spec.sha256:
                    expected = (
                        spec.sha256[0] if len(spec.sha256) == 1 else spec.sha256[index]
                    )
                    actual = _sha256_file(target)
                    if actual != expected.lower():
                        raise DatasetCacheError(
                            f"sha256 mismatch for {redact_url(url)}: "
                            f"expected {expected}, got {actual}"
                        )
                if fmt == "file":
                    shutil.move(str(target), str(unpack_dir / target.name))
                else:
                    _extract_archive(target, unpack_dir, fmt, spec.strip_components)
                    # Zero leftover archives: delete immediately after extraction.
                    target.unlink(missing_ok=True)
            ready_dir = self.ready_root / spec.key
            self._promote(unpack_dir, ready_dir)
            self._write_metadata(spec, ready_dir)
            self._touch_last_used(spec.key)
            effective = self._link_mount(mount_path, ready_dir)
            self._pin(spec.key, pin, dry_run)
            return HydrationResult(spec.key, ready_dir, effective, "downloaded", downloaded)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _promote(self, unpack_dir: Path, ready_dir: Path) -> None:
        self.ready_root.mkdir(parents=True, exist_ok=True)
        backup = None
        if ready_dir.exists():
            backup = self.staging_root / (
                f"{ready_dir.name}.old.{os.getpid()}.{time.time_ns()}"
            )
            os.rename(ready_dir, backup)
        try:
            os.rename(unpack_dir, ready_dir)
        except OSError:
            if backup is not None and backup.exists():
                os.rename(backup, ready_dir)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)

    def _write_metadata(self, spec: DatasetSpec, ready_dir: Path) -> None:
        now = self._clock()
        metadata = {
            "key": spec.key,
            "fingerprint": spec.fingerprint(),
            "format": spec.resolved_format(),
            # Presigned query strings are stripped before they touch disk.
            "urls": [redact_url(url) for url in spec.urls],
            "sha256_provided": bool(spec.sha256),
            "size_gb": spec.size_gb,
            "strip_components": spec.strip_components,
            "created_at": now,
            "last_used_at": now,
        }
        self._atomic_write_json(self._metadata_path(spec.key), metadata)

    # -- eviction & housekeeping ------------------------------------------

    def _entry_size(self, payload: Path) -> int:
        total = 0
        for path in payload.rglob("*"):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except OSError:
                continue
        return total

    def _read_last_used(self, metadata_path: Path) -> float:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            return float(metadata.get("last_used_at") or 0.0)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return 0.0

    def _pin_alive(self, path: Path) -> bool:
        parts = path.name.rsplit(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            return False
        pid = int(parts[1])
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def _is_pinned_live(self, key: str) -> bool:
        alive = False
        for path in self.pins_root.glob(f"{key}.*.pin"):
            if self._pin_alive(path):
                alive = True
            else:
                path.unlink(missing_ok=True)  # dead-PID pins are garbage
        return alive

    def _is_locked(self, key: str) -> bool:
        lock_path = self.locks_root / f"{key}.lock"
        try:
            handle = open(lock_path, "a+")
        except OSError:
            return True
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError):
            return True
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            return False
        finally:
            handle.close()

    def evict_lru(
        self,
        required_free_bytes: int = 0,
        *,
        protected_keys: set[str] | None = None,
    ) -> list[str]:
        protected = set(protected_keys or set()) | set(self.local_map)
        candidates: list[tuple[float, str, Path, int]] = []
        for metadata_path in self.ready_root.glob("*.ready.json"):
            key = metadata_path.name[: -len(".ready.json")]
            payload = self.ready_root / key
            if not payload.is_dir() or key in protected:
                continue
            if self.local_map.get(key) or self._search_dir_hit(key):
                continue  # never touch locally referenced datasets
            if self._is_pinned_live(key) or self._is_locked(key):
                continue
            candidates.append(
                (self._read_last_used(metadata_path), key, metadata_path, self._entry_size(payload))
            )
        candidates.sort()
        evicted: list[str] = []
        for _last_used, key, metadata_path, _size in candidates:
            if self._satisfied(required_free_bytes):
                break
            shutil.rmtree(self.ready_root / key, ignore_errors=True)
            metadata_path.unlink(missing_ok=True)
            for pin in self.pins_root.glob(f"{key}.*.pin"):
                pin.unlink(missing_ok=True)
            evicted.append(key)
        return evicted

    def _satisfied(self, required_free_bytes: int) -> bool:
        # Single source of truth: eviction stops exactly when the disk guard
        # would no longer refuse the download.
        return not self._below_waterline(required_free_bytes)

    def cleanup_stale_pins(self) -> int:
        removed = 0
        for path in sorted(self.pins_root.glob("*.pin")):
            if not self._pin_alive(path):
                path.unlink(missing_ok=True)
                removed += 1
        return removed

    def cleanup_stale_staging(self) -> int:
        now = self._clock()
        removed = 0
        for path in sorted(self.staging_root.iterdir()):
            try:
                age = now - path.stat().st_mtime
            except OSError:
                continue
            if age > _STAGING_MAX_AGE_SECONDS:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
                removed += 1
        return removed

    def release_pins(self) -> None:
        for path in sorted(self.pins_root.glob(f"*.{os.getpid()}.pin")):
            path.unlink(missing_ok=True)


# -- task-side helpers ----------------------------------------------------


def _spec_to_dict(spec: DatasetSpec) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if len(spec.urls) == 1:
        payload["url"] = spec.urls[0]
    else:
        payload["urls"] = list(spec.urls)
    payload["format"] = spec.format
    if spec.sha256:
        payload["sha256"] = list(spec.sha256) if len(spec.sha256) > 1 else spec.sha256[0]
    if spec.size_gb:
        payload["size_gb"] = spec.size_gb
    if spec.strip_components:
        payload["strip_components"] = spec.strip_components
    if spec.mount_path:
        payload["mount_path"] = spec.mount_path
    return payload


def declare_datasets(
    task: Any,
    specs: Mapping[str, Any],
    *,
    config_name: str = "datasets",
) -> dict[str, DatasetSpec]:
    """Validate specs and publish them on the task as a YAML config object."""
    parsed = parse_dataset_specs(specs)
    payload = {spec.key: _spec_to_dict(spec) for spec in parsed.values()}
    text = yaml.safe_dump({"datasets": payload}, sort_keys=True)
    setter = getattr(task, "set_configuration_object", None)
    if callable(setter):
        setter(name=config_name, config_text=text, config_type="yaml")
    else:
        task.connect_configuration(text, name=config_name)
    return parsed


def _configuration_value(task: Any, config_name: str) -> Any:
    configuration = getattr(task, "configuration", None)
    if configuration is None:
        return None
    item = None
    if isinstance(configuration, Mapping):
        item = configuration.get(config_name)
    else:
        for entry in configuration:
            name = getattr(entry, "name", None)
            if name is None and isinstance(entry, Mapping):
                name = entry.get("name")
            if name == config_name:
                item = entry
                break
    if item is None:
        return None
    if isinstance(item, Mapping):
        return item.get("value")
    value = getattr(item, "value", None)
    if value is not None:
        return value
    return item if isinstance(item, str) else None


def read_task_datasets(task: Any, *, config_name: str = "datasets") -> dict[str, DatasetSpec]:
    """Read declared datasets from a live Task or an APIClient task object."""
    if task is None:
        return {}
    raw = None
    getter = getattr(task, "get_configuration_object", None)
    if callable(getter):
        try:
            raw = getter(config_name)
        except TypeError:
            raw = getter(name=config_name)
    if not raw:
        raw = _configuration_value(task, config_name)
    if not raw:
        return {}
    try:
        return parse_dataset_specs(raw)
    except DatasetValidationError as exc:
        logger.warning("ignoring malformed datasets configuration: %s", exc)
        return {}


def _default_cache_root() -> str:
    content = Path("/content")
    if content.is_dir():
        probe = content / f".data_cache_probe_{os.getpid()}"
        try:
            probe.touch()
            probe.unlink()
            return str(content / "clearml_data_cache")
        except OSError:
            pass
    return str(Path.home() / ".cache" / "clearml_data_cache")


def ensure_datasets(
    task: Any | None = None,
    specs: Mapping[str, Any] | None = None,
    *,
    cache_root: str | Path | None = None,
    mount_root: str | Path | None = None,
    local_map: Mapping[str, str | Path] | None = None,
    local_search_dirs: list[str | Path] | None = None,
    min_free_gb: float | None = None,
    min_free_pct: float | None = None,
    connections: int | None = None,
    config_name: str = "datasets",
) -> dict[str, Path]:
    """Two-call task API: hydrate datasets and return ``{key: mount_path}``."""
    env = os.environ
    resolved_cache_root = (
        cache_root or env.get("CLEARML_DATA_CACHE_ROOT") or _default_cache_root()
    )
    resolved_mount_root = mount_root or env.get("CLEARML_DATA_MOUNT_ROOT") or "/data"
    resolved_local_map = (
        local_map
        if local_map is not None
        else parse_local_map_env(env.get("CLEARML_DATA_LOCAL_MAP"))
    )
    resolved_search_dirs = (
        local_search_dirs
        if local_search_dirs is not None
        else parse_search_dirs_env(env.get("CLEARML_DATA_SEARCH_DIRS"))
    )
    resolved_min_free_gb = float(
        min_free_gb
        if min_free_gb is not None
        else (env.get("CLEARML_DATA_MIN_FREE_GB") or 5.0)
    )
    resolved_min_free_pct = float(
        min_free_pct
        if min_free_pct is not None
        else (env.get("CLEARML_DATA_MIN_FREE_PCT") or 5.0)
    )
    resolved_connections = int(
        connections
        if connections is not None
        else (env.get("CLEARML_DATA_CONNECTIONS") or 16)
    )
    merged: dict[str, DatasetSpec] = {}
    if task is not None:
        merged.update(read_task_datasets(task, config_name=config_name))
    if specs:
        merged.update(parse_dataset_specs(specs))
    if not merged:
        return {}
    cache = DatasetCache(
        resolved_cache_root,
        resolved_mount_root,
        local_map=resolved_local_map,
        local_search_dirs=resolved_search_dirs,
        min_free_gb=resolved_min_free_gb,
        min_free_pct=resolved_min_free_pct,
        connections=resolved_connections,
    )
    results = cache.hydrate_all(merged, mode="hydrate", pin=True)
    return {key: result.mount_path for key, result in results.items()}
