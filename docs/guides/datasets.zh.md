# 数据集缓存

创建任务时声明一次数据集，运行时再 hydrate。worker 侧的预取守护进程会在当前任务运行期间提前下载后续任务的数据集。

## 这两次调用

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

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `url` 或 `urls` | str 或 list | `http(s)` URL。可以是一个 URL，也可以是同一压缩包的多个分卷 |
| `format` | str | `auto`（默认）根据 URL 路径推断格式；也可指定 `tar`、`tar.gz`、`tgz`、`tar.bz2`、`tar.xz`、`zip`、`file` |
| `sha256` | str 或 list | 一个摘要，或每个 URL 一个摘要。设置后即作为缓存指纹 |
| `size_gb` | float | 下载开始前供磁盘保护使用的估算值 |
| `mount_path` | str | 数据集的挂载位置；默认 `/data/<key>` |

`ensure_datasets(task=None, specs=...)` 在没有任务时也可以直接传入 specs。

## `clearml-colab-prefetch`

启用 `data_cache.enable_prefetch: true` 后，bootstrap 会从 `data_cache.package_spec` 安装预取 CLI，并在 agent 旁边启动它：

```text
nohup nice -n 15 env ... clearml-colab-prefetch --queues <q0> <q1> ... --worker-id <id> --lookahead 3
```

它会列出 worker 所监听队列中的等待任务，读取它们的 `datasets` 配置对象，并提前 hydrate 最多 `lookahead` 个任务的数据集。等任务自己调用 `ensure_datasets` 时，内容已经在缓存里，挂载直接命中缓存。

## 常驻机器上零重复下载

工作站上已经有的数据集不应再下载一次。列出已有位置：

```yaml
data_cache:
  local_map:
    corpus: /mnt/datasets/corpus      # exact key -> directory
  local_search_dirs:
    - /mnt/datasets                   # any directory named like the key
```

或者使用 worker bootstrap 已注入的环境变量：

```bash
CLEARML_DATA_LOCAL_MAP='{"corpus": "/mnt/datasets/corpus"}'   # or corpus=/mnt/datasets/corpus
CLEARML_DATA_SEARCH_DIRS=/mnt/datasets:/data/existing
```

匹配到的数据集会以**符号链接**方式挂载：不需要 HTTP 请求，也不拷贝磁盘，并且 LRU 淘汰不会动 `local_map` 或 `local_search_dirs` 引用的路径。

## 下载

- **只用预签名 GET，从不用 HEAD。** 预签名 URL 通常只对 `GET` 签名，对 `HEAD` 会返回 `403`。缓存通过 `GET` 加 `Range: bytes=0-0` 探测文件大小，并读取 `Content-Range`。若服务器忽略 `Range` 而返回 `200`，则直接复用该响应体，不再发第二次请求。
- **并行分段。** 文件被拆分为 `data_cache.connections`（默认 16）个区间。设置 `data_cache.install_aria2: true` 时由 `aria2c` 下载；否则由标准库逐个区间流式下载。
- **刷新后的预签名 URL 仍命中缓存。** 指纹忽略查询字符串，只使用对象路径，或者声明了 `sha256` 时使用该摘要。
- **校验。** 声明的 `sha256` 摘要会被验证。压缩包中含绝对路径、`..` 或逃逸出挂载点的链接的成员会被拒绝。

## 磁盘水位

可用空间低于 `data_cache.min_free_gb`（默认 25）或 `data_cache.min_free_pct`（默认 15）时，下载会拒绝启动，并抛出 `InsufficientDiskSpaceError`，而不是因 `ENOSPC` 崩溃。在预取守护进程中，该任务会被跳过并稍后重试。

## 安全的 LRU 淘汰

缓存超过 `data_cache.max_cache_gb`（默认 0，即不限制），或下载需要腾出空间时，会淘汰最久未使用的数据集，唯一的限制是不删除正在被活跃进程使用的内容。

- 每次 hydrate 都会在缓存根目录下写入一个 pin 文件 `<key>.<pid>.pin`；PID 已不存在的 pin 文件会被自动清理。
- 淘汰会跳过被 pin 的 key、处于活跃锁下的 key，以及 `local_map` / `local_search_dirs` 可到达的所有内容。

## 环境变量

| 变量 | 覆盖项 |
| --- | --- |
| `CLEARML_DATA_CACHE_ROOT` | `data_cache.cache_root` |
| `CLEARML_DATA_MOUNT_ROOT` | `data_cache.mount_root` |
| `CLEARML_DATA_LOCAL_MAP` | `data_cache.local_map` |
| `CLEARML_DATA_SEARCH_DIRS` | `data_cache.local_search_dirs` |
| `CLEARML_DATA_MIN_FREE_GB`, `CLEARML_DATA_MIN_FREE_PCT` | 水位（未设置时前台默认 5 / 5） |
| `CLEARML_DATA_CONNECTIONS` | `data_cache.connections` |
