"""Command-line entry point for the Colab pool autoscaler.

``SIGINT`` / ``SIGTERM`` stop keepalive threads and return. They do not stop
Colab sessions, so a container restart does not kill a running training job.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from typing import Any

from .config import ConfigError, ScalerConfig, apply_clearml_env, load_config
from .driver import ColabDriver
from .redact import RedactFilter, RedactingFormatter, redact
from .scaler import ColabPoolScaler

logger = logging.getLogger("clearml_colab_autoscaler")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="clearml-colab-autoscaler",
        description="ClearML Colab GPU pool autoscaler",
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log WOULD_* decisions without creating, stopping, or preempting anything",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single reconcile tick and exit",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Seconds between ticks (default: config value, or 15)",
    )
    return parser.parse_args(argv)


def configure_logging() -> None:
    formatter = RedactingFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    handler.addFilter(RedactFilter())
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    package_logger = logging.getLogger("clearml_colab_autoscaler")
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = True
    if not root.handlers:
        root.addHandler(handler)


def make_api_client(config: ScalerConfig) -> object:
    apply_clearml_env(config)
    from clearml.backend_api.session.client import APIClient

    return APIClient()


def build_scaler(
    config: ScalerConfig, *, dry_run: bool, async_spin_up: bool | None = None
) -> ColabPoolScaler:
    driver = ColabDriver.from_scaler_config(config)
    api_client = make_api_client(config)
    return ColabPoolScaler(
        config, driver, api_client, dry_run=dry_run, async_spin_up=async_spin_up
    )


def install_signal_handlers(stop_event: threading.Event) -> dict[int, Any]:
    previous: dict[int, Any] = {}

    def handle(signum: int, _frame: object) -> None:
        logger.info(
            "received signal %s; shutting down keepalive without stopping Colab sessions",
            signum,
        )
        stop_event.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.signal(signum, handle)
    return previous


def restore_signal_handlers(previous: dict[int, Any]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def run(
    scaler: ColabPoolScaler,
    *,
    once: bool,
    poll_interval: float,
    stop_event: threading.Event,
) -> int:
    scaler.reconcile_keepalive()
    try:
        if once:
            scaler.tick()
            return 0
        while not stop_event.is_set():
            try:
                scaler.tick()
            except Exception as exc:
                logger.error("reconcile tick failed: %s", redact(str(exc)))
            stop_event.wait(poll_interval)
        return 0
    finally:
        scaler.shutdown()


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    try:
        args = parse_args(argv)
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error("configuration error: %s", redact(str(exc)))
        return 2
    if args.poll_interval is not None:
        if args.poll_interval <= 0:
            logger.error("poll-interval must be > 0")
            return 2
        config.poll_interval_seconds = args.poll_interval
    try:
        scaler = build_scaler(
            config, dry_run=args.dry_run, async_spin_up=False if args.once else None
        )
    except Exception as exc:
        logger.error("failed to start scaler: %s", redact(str(exc)))
        return 1
    stop_event = threading.Event()
    previous = install_signal_handlers(stop_event)
    try:
        return run(
            scaler,
            once=args.once,
            poll_interval=config.poll_interval_seconds,
            stop_event=stop_event,
        )
    except Exception as exc:
        logger.error("scaler failed: %s", redact(str(exc)))
        return 1
    finally:
        restore_signal_handlers(previous)


if __name__ == "__main__":
    sys.exit(main())
