"""Use ``ColabDriver`` directly as a ClearML ``CloudDriver``.

The scaler normally builds the driver for you. This script shows the two calls
that matter when you embed the driver in your own automation:

1. ``load_config`` reads the same YAML and ``COLAB_SCALER_*`` overrides.
2. ``ColabDriver.from_scaler_config`` maps every field onto the driver.

The driver implements the five ``CloudDriver`` hooks: ``kind``,
``instance_type_key``, ``instance_id_command``, ``spin_up_worker``, and
``spin_down_worker``. ``spin_down_worker`` is the guarded one: it refuses any
session id that does not start with ``session_prefix``, so sibling sessions such
as manual notebooks are never stopped. Nothing here creates or stops a runtime;
it only checks the wiring.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from clearml.automation.cloud_driver import CloudDriver

from clearml_colab_autoscaler.config import load_config
from clearml_colab_autoscaler.driver import ColabDriver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Scaler YAML config")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    driver = ColabDriver.from_scaler_config(config)

    # The three introspection hooks ClearML calls before any allocation.
    assert isinstance(driver, CloudDriver)
    print(f"kind: {driver.kind()}")
    print(f"instance_type_key: {driver.instance_type_key()}")
    print(f"instance_id_command: {driver.instance_id_command()}")
    print(f"session_prefix: {driver.session_prefix} (spin_down refuses anything else)")
    for pool in config.pools:
        extra = f" (+{', '.join(pool.extra_queues)})" if pool.extra_queues else ""
        print(f"  {pool.name}: {', '.join(pool.queues)}{extra} -> {' -> '.join(pool.tiers)}")
    accounts = config.resolved_accounts()
    print(f"accounts: {', '.join(account.name for account in accounts)}")
    print(f"multi-account: {driver.is_multi_account}")
    print(f"tier_limits: {driver.tier_limits}")
    print(f"max_account_gpu: {driver.max_account_gpu}, max_account_tpu: {driver.max_account_tpu}")

    # The resource dict a caller hands to spin_up_worker. A standalone driver
    # takes its limits from here; the scaler fills them in from the pools.
    resource = {
        "tier_fallback": ["L4", "T4"],
        "queues": ["main"],
        "tier_limits": {"L4": 2},
        "max_account_gpu": None,
        "max_account_tpu": 1,
        "min_cu_balance": 0.0,
        "tier_min_cu_balance": {},
    }
    print(f"resolve_tiers: {driver.resolve_tiers(resource)}")
    print(f"resolve_queues_for_tier(L4): {driver.resolve_queues_for_tier(resource, 'L4', 'main')}")

    # The ironclad guard: a non-managed id never reaches `colab stop`.
    try:
        driver.spin_down_worker("manual-notebook-123")
    except ValueError as exc:
        print(f"spin_down refused: {exc}")


if __name__ == "__main__":
    main()
