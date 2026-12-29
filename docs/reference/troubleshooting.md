# Troubleshooting

## HTTP 412 from `colab new`

`412` is an allocation refusal: the account has no matching runtime available right now. The scaler treats it like any allocation failure: the account and tier cool down for 120 seconds, the next account in policy order is tried, then the next tier of the queue's pool.

- Confirm with `clearml-colab-autoscaler status`: the account's sessions may already sit at a `tier_limits`, `max_account_gpu`, or `max_account_tpu` cap.
- Add accounts or lower the per-account caps.
- If every account refuses, the tick logs `SPIN_UP_FAILED` for the queue and retries after `max_alloc_backoff_seconds`.

## HTTP 502 on an allocation

`502 Bad Gateway` from Colab's frontend gateway has two causes seen in production:

1. **A first-time Colab account has not accepted the Terms of Service.** Open `https://colab.research.google.com/` once in a browser with that account before its first runtime allocation. `auth login` prints this reminder.
2. **Backend TPU capacity timeout at about 240 seconds.** GPU tiers often allocate in seconds, while TPU pools can time out at the gateway: `V6E1` in general, and `V5E1` during peak US hours.

    - Prefer `V5E1` as the primary reliable TPU tier.
    - If 502 persists, verify the account is activated with a quick GPU probe (allocate a `T4` once by hand or with `colab new`), and keep `create_request_timeout_seconds` at 300 so the scaler, not the gateway, owns the timeout.

Like 412 and 503, a 502 is an allocation failure: the account and tier cool down and the next account or tier is tried.

## HTTP 503 and `TooManyAssignmentsError`

Same handling as 412. The scaler sets `COLAB_CLI_ASSIGN_RETRIES=0` so the CLI returns at once instead of retrying inside `colab new`, and the scaler owns the retry order. `502`, `504`, `429`, `Allocation refused`, `QUOTA_DENIED`, and `DENYLISTED` take the same path.

## Cold TPU timeouts

A cold `V5E1` or `V6E1` assignment can take several minutes, longer than the CLI's default HTTP timeout.

- `colab.create_request_timeout_seconds` (default 300) is exported as `COLAB_CLI_REQUEST_TIMEOUT`. Never wrap `colab new` in a shorter process timeout.
- When the request does time out, the session may still be created on Google's side. The scaler keeps watching for the new `[?]` endpoint for `scaler.orphan_cleanup_delay_seconds` (default 60) and, if one appears, unassigns it; a fully named leftover session is stopped instead. The watch runs at the end of each tick and never while a spin-up is in flight.
- A leftover that still appears in `colab sessions` under your prefix after a few ticks can be stopped by hand; the prefix guard only protects sessions **not** starting with `colab.session_prefix`.

## Cloudflare Tunnel 100 MB request limit

Cloudflare's free plan caps a single **request body** at 100 MB. The cap applies to **uploads**: a Colab VM pushing one artifact or checkpoint larger than 100 MB to `worker_files_server` through the tunnel gets `413 Payload Too Large`. Downloads are not affected by this limit.

- Keep each uploaded file under 100 MB, or split a large artifact into several files.
- Set ClearML `output_uri` to an S3, R2, or GCS location so artifacts and models upload to object storage directly and never cross the tunnel.
- Raise the limit on a paid plan, or serve the files host from a different proxy. See [Quickstart](../getting-started/quickstart.md#2-public-worker-urls).

Separately, for fast dataset hydration prefer the cache's parallel range downloads (`data_cache.enable_prefetch`, `data_cache.connections`): they make fetching large datasets faster and do not work around the upload limit.

## Zombie dequeue after a stop

When the scaler stops a session, the agent inside the terminating VM can poll the queue one last time and dequeue a freshly re-enqueued task, which then dies with the VM.

- The scaler remembers the stopped worker for 90 seconds and defers any recovery of that worker's task while ClearML still lists the worker online, for up to 60 seconds of that window.
- A task the dying agent did grab is detected as a second recovery on the same lineage and cloned again.
- If you see `ORPHAN_RECOVERY_DEFERRED` in the logs, this is working as intended.

## Ghost-worker sweep

A task bound to a managed worker that vanished from both `colab sessions` and ClearML is a ghost. After `scaler.ghost_worker_grace_seconds` (default 120) it is recovered: cloned when it has artifacts or iterations (`clone_if_progress`), else reset.

- Recoveries along one lineage stop at `scaler.max_orphan_recoveries` (default 3) with `ORPHAN_RECOVERY_CAP_REACHED`. Raise the cap, or fix the cause (evictions, out-of-memory, the 24 h runtime wall).
- The sweep runs at most every 30 seconds and never in a tick that already queried after a stop.
- External workers and live managed workers are never touched.

## Keepalive websocket drops

The rotating kernel heartbeat talks to the Jupyter server over a websocket that drops now and then on a Colab VM. That is expected.

- A transient disconnect (`connection lost`, `connection reset`, `websocket`, `timed out`, ...) is logged as a warning **once** per session; repeats are debug, and the recovery is an info line.
- Only `keepalive.max_consecutive_misses` (default 2) missed heartbeats in a row count the session as lost, after which it is stopped and its task recovered.
- If you see the same session recovering repeatedly, the VM is unstable; lower `keepalive.rotate_seconds` or check the account.

## `/healthz` answers 503

- `clearml_ok` is false: the scaler could not reach the ClearML API on its last tick. Check the `api_server` host and the credentials.
- The last tick is older than `health_stale_seconds`: a tick is hanging or the process is overloaded. Look for a slow `colab` call or a webhook that keeps timing out; `webhook_timeout_seconds` bounds the latter.
- Right after a start, the first `health_stale_seconds` are a grace period.

## `doctor` warns about a worker URL

A `worker_*_server` host that looks internal (`apiserver`, a private IP, a `.local` name) gets a WARN: Colab VMs are on the public internet and cannot dial it. Point it at the public proxy; see [Quickstart](../getting-started/quickstart.md#2-public-worker-urls).

## Unknown configuration key

`unknown config key <name>` means the YAML has a key the scaler does not know. Keys are rejected, not ignored, so a typo cannot silently disable a safety. The full list is in the [Configuration reference](configuration.md).
