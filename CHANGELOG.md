# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-23

### Added

- `/healthz` and Prometheus `/metrics` on the standard library's HTTP server,
  no extra dependency. Set `metrics_port` to enable; `metrics_bind` (default
  `0.0.0.0`) and `health_stale_seconds` (default 120) tune it. `/healthz`
  returns 200 during startup and while ClearML is reachable and the last tick
  is fresh, otherwise 503.
- The Docker image runs a `HEALTHCHECK` against `/healthz`. It is skipped
  unless `COLAB_SCALER_METRICS_PORT` is set.
- Webhook alerts in `generic`, `slack`, `discord`, and `feishu` formats:
  `webhook_url`, `webhook_format`, `webhook_cooldown_seconds` (default 1800),
  and `webhook_timeout_seconds` (default 10). Forwarded events are the three
  monitor diagnostics, `BALANCE_LOW`, orphan recoveries, the recovery cap, and
  failed spin-ups, each deduplicated per event and subject.
- Support for Python 3.10 through 3.13, a `py.typed` marker, and `mypy` and
  `ruff format` checks in CI and the release workflow.

### Changed

- `scaler.py` is split into `state.py`, `recovery.py`, `upgrade.py`, and
  `spinup.py`; `driver.py` into `bootstrap.py` and `orphan_watch.py`. The
  former import paths keep working.
- CI runs lint, format, type-check, and tests with an 85% coverage floor on
  every supported Python version, and builds the image on pull requests.

### Fixed

- A transient keepalive disconnect is logged once as a warning; repeats are
  debug and the recovery is an info line.

## [0.7.0] - 2026-12-23

### Added

- Subcommands `run`, `auth login`, `init-queues`, `doctor`, and `status`, plus
  `--version`. A flag-only invocation still works and is parsed as `run`.
- `auth login` mints a standard `authorized_user` ADC file for any Colab
  account with an OAuth2 PKCE flow and no `gcloud`. The OAuth client is read
  from the `google-colab-cli` installation; nothing is embedded in this repo.
- `init-queues` creates the watched ClearML queues that are missing.
- `doctor` runs PASS/WARN/FAIL pre-flight checks: config, `state_dir`, the
  Colab binary, the ClearML API and queues, worker URLs, and every account.
- `status` prints a read-only view of accounts, sessions, workers, and backlog.
- `ghost_worker_grace_seconds` (default 120) and `max_orphan_recoveries`
  (default 3) settings.
- Open-source governance: `CONTRIBUTING.md`, `SECURITY.md`,
  `CODE_OF_CONDUCT.md`, issue and pull request templates, Dependabot, and a
  tag-driven release workflow with an opt-in PyPI publish.

### Fixed

- A task recovered after a session eviction could be dequeued again by the
  agent inside the terminating VM. Recovery now waits while that worker is
  still listed online in ClearML, for up to 60 seconds.
- Tasks bound to a managed worker that vanished from both `colab sessions`
  and ClearML are recovered after `ghost_worker_grace_seconds`.
- Recovery along one task lineage stops at `max_orphan_recoveries` and
  reports `ORPHAN_RECOVERY_CAP_REACHED` once instead of looping.
- The account-routing keepalive test no longer depends on thread timing.

### Changed

- The Docker image pins `google-colab-cli` to the 0.8.x line, and contract
  tests cover its session and usage output, including the update banner.

## [0.6.0] - 2026-12-22

### Added

- Native multi-account pools through `colab.accounts`: one scaler schedules
  every configured Google account, each with its own ADC file and an isolated
  `google-colab-cli` session store.
- Cross-account failover on HTTP 412/503, per-account L4 and TPU caps,
  account-tier cooldowns, and low CU balance.
- `account_selection_policy`: `highest_balance`, `priority`, or `round_robin`.
- Per-account CU balance and usage rate in the monitor task (`acct:<name>`).

## [0.5.2] - 2026-12-21

### Added

- `create_request_timeout_seconds` (default 300), supplied to the CLI as
  `COLAB_CLI_REQUEST_TIMEOUT` unless the environment sets it.
- `orphan_cleanup_delay_seconds` (default 60): a short watch that unassigns
  an endpoint that appears after a failed create, reusing the regular tick.

### Fixed

- `colab new` allocation timeouts are classified as capacity failures, so
  multi-tier queues fall through to the next tier.

## [0.5.1] - 2026-12-21

### Added

- Non-blocking per-lane spin-up (`async_spin_up`, default on): a slow
  allocation on one lane no longer stalls other lanes, scale-down, recovery,
  or telemetry. `--once` stays synchronous.
- Redacted warnings and lifecycle events are forwarded to the
  `DevOps / Colab Pool Monitor` console (`monitor_forward_logs`, default on).

### Fixed

- A failed `colab new` now cleans up the endpoint it left behind, stopping the
  exact named session or unassigning a brand-new unnamed `[?]` endpoint of the
  requested tier only.

## [0.5.0] - 2026-12-20

### Added

- Native Colab TPU queues (`V5E1`, `V6E1`), validated as strictly isolated
  from GPU queues, with `--tpu` provisioning and `--cpu-only` agents.
- Artifact-preserving orphan recovery (`orphan_recovery_mode`): a task with
  artifacts or iterations is stopped and cloned instead of reset.

## [0.4.0] - 2026-12-12

### Added

- Declarative dataset hydration (`declare_datasets`, `ensure_datasets`) with a
  managed cache, reuse of local copies, and a disk-waterline guard.
- Optional dataset prefetch of upcoming queued tasks (`enable_prefetch`).

## [0.3.1] - 2026-12-11

### Fixed

- Tasks dequeued during the worker shutdown race are stopped, reset, and
  re-enqueued (`RECOVER_ORPHAN_TASK`).
- Calibrated compute-unit rates and the default maximum worker age.

## [0.3.0] - 2026-12-10

### Added

- `colab usage` support and a pool monitor task (`DevOps / Colab Pool Monitor`)
  with balance, idle burn, and GPU health.
- Alerts for warm GPUs left idle and for underutilized busy workers.
- Low-balance guards for spin-up.

## [0.2.3] - 2026-12-10

### Fixed

- The source task's original `org_pip` requirements are restored on clone.
- The agent's abort callback is registered, and the upgrade waits for the
  source worker to release the task before the cutover.

## [0.2.2] - 2026-12-09

### Fixed

- Per-lane backoff is stamped after a spin-up completes, so a slow allocation
  does not shorten the next cooldown.

## [0.2.1] - 2026-12-09

### Fixed

- Backoff is isolated per lane, so a failing high tier no longer starves the
  others.
- TLS and connection errors during allocation are treated as transient and do
  not count as allocation failures.

## [0.2.0] - 2026-12-09

### Added

- Tiered queues, per-tier idle retention, and GPU upgrade that acquires the
  larger runtime before cloning a task.

## [0.1.0] - 2026-12-09

### Added

- ClearML `CloudDriver` plugin for Colab and a multi-priority Colab GPU pool
  autoscaler with keepalive, idle scale-down, and redaction of secrets.

[Unreleased]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/rxho/clearml-colab-autoscaler/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/rxho/clearml-colab-autoscaler/compare/f53a59c...v0.2.0
