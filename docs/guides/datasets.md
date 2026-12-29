# Datasets in two calls

Declare datasets once when the task is created, hydrate them at runtime. The worker-side prefetch daemon downloads the next tasks' datasets while the current task still runs.

## The two calls

```python
from clearml_colab_autoscaler import declare_datasets, ensure_datasets

# Task setup: validate and publish the spec on the task.
declare_datasets(
    task,
    {
        "corpus": {
            "url": "https://storage.example.com/datasets/corpus.tar.gz",
            "sha256": "<digest>",  # optional; refreshed presigned URLs are fine
            "size_gb": 6.5,  # optional early disk-guard estimate
            "strip_components": 1,  # optional, tar/zip only
            "mount_path": "/data/corpus",  # optional, default /data/<key>
        },
    },
)

# Training runtime: hydrate and get {key: mount_path}.
mounts = ensure_datasets(task)
```

| Field | Type | Meaning |
| --- | --- | --- |
| `url` or `urls` | str or list | `http(s)` URL(s). One URL, or several parts of one archive |
| `format` | str | `auto` (default) derives the format from the URL path; or `tar`, `tar.gz`, `tgz`, `tar.bz2`, `tar.xz`, `zip`, `file` |
| `sha256` | str or list | One digest, or one per URL. When set it is the cache fingerprint |
| `size_gb` | float | Estimate used by the disk guard before the download starts |
| `strip_components` | int | Leading path components to drop when unpacking |
| `mount_path` | str | Where the dataset appears; default `/data/<key>` |

`ensure_datasets(task=None, specs=...)` also accepts specs directly when there is no task.

## `clearml-colab-prefetch`

With `data_cache.enable_prefetch: true`, the bootstrap installs the prefetch CLI from `data_cache.package_spec` and starts it next to the agent:

```text
nohup nice -n 15 env ... clearml-colab-prefetch --queues <q0> <q1> ... --worker-id <id> --lookahead 3
```

It lists the tasks waiting in the worker's queues, reads their `datasets` configuration objects, and hydrates up to `lookahead` tasks ahead. When the task then calls `ensure_datasets`, the content is already in the cache and the mount is instant.

## Zero-duplication on resident machines

A workstation that already holds a dataset should not download it again. List the existing locations:

```yaml
data_cache:
  local_map:
    corpus: /mnt/datasets/corpus      # exact key -> directory
  local_search_dirs:
    - /mnt/datasets                   # any directory named like the key
```

Or with the environment the worker bootstrap already injects:

```bash
CLEARML_DATA_LOCAL_MAP='{"corpus": "/mnt/datasets/corpus"}'   # or corpus=/mnt/datasets/corpus
CLEARML_DATA_SEARCH_DIRS=/mnt/datasets:/data/existing
```

A matched dataset is **symlinked** into place: zero HTTP requests, zero disk copies, and the LRU eviction never touches a path referenced by `local_map` or `local_search_dirs`.

## Downloads

- **Presigned GET, never HEAD.** Presigned URLs are commonly signed for `GET` only and answer `403` to `HEAD`. The cache probes size with `GET` and `Range: bytes=0-0`, reading `Content-Range`. A server that ignores `Range` returns `200`, and that body is reused instead of a second request.
- **Parallel ranges.** Files are split into `data_cache.connections` (default 16) ranges. With `data_cache.install_aria2: true`, `aria2c` performs the download; otherwise the standard library streams each range.
- **Refreshed presigned URLs hit the cache.** The fingerprint ignores the query string and uses the object path, or the `sha256` when declared.
- **Validation.** Declared `sha256` digests are verified. Archive members with absolute paths, `..`, or links escaping the mount are rejected.

## Disk waterline

Downloads refuse to start when free space is below `data_cache.min_free_gb` (default 25) or `data_cache.min_free_pct` (default 15), raising `InsufficientDiskSpaceError` instead of crashing with `ENOSPC`. In the prefetch daemon the task is skipped and retried later.

## Safe LRU eviction

When the cache exceeds `data_cache.max_cache_gb` (default 0, unlimited) or a download needs room, the least recently used datasets are evicted with one rule: never delete what a live process is using.

- Every hydrate writes a pin file `<key>.<pid>.pin` under the cache root; pin files whose PID is gone are cleaned automatically.
- Eviction skips pinned keys, keys held under an active lock, and everything reachable from `local_map` / `local_search_dirs`.

## Environment

| Variable | Overrides |
| --- | --- |
| `CLEARML_DATA_CACHE_ROOT` | `data_cache.cache_root` |
| `CLEARML_DATA_MOUNT_ROOT` | `data_cache.mount_root` |
| `CLEARML_DATA_LOCAL_MAP` | `data_cache.local_map` |
| `CLEARML_DATA_SEARCH_DIRS` | `data_cache.local_search_dirs` |
| `CLEARML_DATA_MIN_FREE_GB`, `CLEARML_DATA_MIN_FREE_PCT` | Waterline (foreground default 5 / 5 when unset) |
| `CLEARML_DATA_CONNECTIONS` | `data_cache.connections` |
