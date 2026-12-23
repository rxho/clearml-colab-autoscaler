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

from . import __version__
from .config import ConfigError, ScalerConfig, apply_clearml_env, load_config
from .driver import ColabDriver
from .redact import RedactFilter, RedactingFormatter, redact
from .scaler import ColabPoolScaler

logger = logging.getLogger("clearml_colab_autoscaler")


SUBCOMMANDS = ("run", "auth", "init-queues", "doctor", "status")
_GLOBAL_FLAGS = ("--help", "-h", "--version")


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clearml-colab-autoscaler",
        description="ClearML Colab GPU pool autoscaler",
        epilog=(
            "Calling the scaler with only run flags, for example "
            "`clearml-colab-autoscaler --config config.yaml`, is equivalent to "
            "`clearml-colab-autoscaler run --config config.yaml`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"clearml-colab-autoscaler {__version__}",
    )
    subparsers = parser.add_subparsers(
        dest="command", metavar="{run,auth,init-queues,doctor,status}"
    )
    run = subparsers.add_parser(
        "run",
        help="Reconcile the pool until stopped (the default command)",
        description="Reconcile ClearML demand with a capped pool of Colab sessions.",
    )
    _add_run_arguments(run)

    from .auth import add_auth_parser
    from .doctor import add_doctor_parser, add_status_parser

    add_auth_parser(subparsers)

    init = subparsers.add_parser(
        "init-queues",
        help="Create the ClearML queues the scaler watches",
        description="Create any watched queue that is missing on ClearML.",
    )
    init.add_argument("--config", required=True, help="Path to the YAML config file")
    init.add_argument(
        "--dry-run",
        action="store_true",
        help="Log WOULD_CREATE for each missing queue without creating it",
    )
    add_doctor_parser(subparsers)
    add_status_parser(subparsers)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line, treating a flag-only invocation as ``run``."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or (arguments[0] not in SUBCOMMANDS and arguments[0] not in _GLOBAL_FLAGS):
        # Legacy form: `clearml-colab-autoscaler --config ...` still works.
        arguments.insert(0, "run")
    return build_parser().parse_args(arguments)


def init_queues_command(args: argparse.Namespace) -> int:
    """Create every watched queue that ClearML does not have yet."""
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error("configuration error: %s", redact(str(exc)))
        return 2
    from .doctor import _queue_names, _target_queues

    try:
        api_client = make_api_client(config)
        existing = set(_queue_names(api_client))
        missing = [name for name in _target_queues(config) if name not in existing]
        already_present = [name for name in _target_queues(config) if name in existing]
        for name in missing:
            if args.dry_run:
                logger.info("WOULD_CREATE queue %s", name)
                continue
            api_client.queues.create(name=name)
            logger.info("created queue %s", name)
    except Exception as exc:
        logger.error("init-queues failed: %s", redact(str(exc)))
        return 1
    verb = "would create" if args.dry_run else "created"
    print(f"{verb}: {len(missing)}, already_present: {len(already_present)}")
    return 0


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
    return ColabPoolScaler(config, driver, api_client, dry_run=dry_run, async_spin_up=async_spin_up)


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


def _attach_observability_and_alerts(scaler: ColabPoolScaler, config: ScalerConfig) -> None:
    """Start /healthz and /metrics when enabled and arm webhook alerting."""
    if config.metrics_port > 0:
        from .observability import ObservabilityServer

        server = ObservabilityServer(
            config.metrics_bind, config.metrics_port, stale_seconds=config.health_stale_seconds
        )
        server.start()
        scaler.attach_observability(server)
    if config.webhook_url:
        from .webhooks import WebhookAlerter

        scaler.attach_webhooks(WebhookAlerter.from_config(config))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "auth":
        from .auth import login_command

        return login_command(args)
    if args.command == "doctor":
        from .doctor import doctor_command

        return doctor_command(args)
    if args.command == "status":
        from .doctor import status_command

        return status_command(args)
    if args.command == "init-queues":
        configure_logging()
        return init_queues_command(args)
    configure_logging()
    try:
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
    try:
        # Long-running mode only: --once and --dry-run never open a socket.
        if not args.once and not args.dry_run:
            _attach_observability_and_alerts(scaler, config)
    except Exception as exc:
        scaler.shutdown()
        logger.error("failed to start observability: %s", redact(str(exc)))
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
