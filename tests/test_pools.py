"""Pool-level behaviour: caps, idle policy, extra queues, floors, and lanes."""

from __future__ import annotations

from pathlib import Path

from clearml_colab_autoscaler.config import ColabAccountConfig, PoolConfig
from clearml_colab_autoscaler.doctor import describe_limits, describe_pool
from test_scaler import NS, Clock, _aware, _entry, _kinds, _queue, _session, _worker, make_scaler

GPU_POOLS = [PoolConfig("gpu", ["gpu-q"], ["L4"]), PoolConfig("tpu", ["tpu-q"], ["V5E1"])]


def _action(scaler, kind: str, queue: str):
    for action in scaler.last_actions:
        if action.kind == kind and action.queue == queue:
            return action
    return None


def test_queue_lane_is_the_pool_name(tmp_path: Path) -> None:
    clock = Clock()
    scaler, _cli, _api = make_scaler(tmp_path, clock, queues=[_queue("gpu-q")], pools=GPU_POOLS)
    assert scaler._queue_lane("gpu-q") == "gpu"
    assert scaler._queue_lane("tpu-q") == "tpu"
    # A queue no pool owns keeps its own name so logs stay readable.
    assert scaler._queue_lane("other") == "other"


def test_pool_cap_skips_only_the_full_pool(tmp_path: Path) -> None:
    clock = Clock()
    running = "cml-colab-l4-run01"
    queues = [
        _queue("gpu-q", [_entry(clock, "g1", 30), _entry(clock, "g2", 30)]),
        _queue("tpu-q", [_entry(clock, "t1", 30)]),
    ]
    pools = [
        PoolConfig("gpu", ["gpu-q"], ["L4"], max_workers=1),
        PoolConfig("tpu", ["tpu-q"], ["V5E1"], max_workers=1),
    ]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(running)],
        workers=[
            _worker(clock, worker_id=f"cml-colab:gpu:L4:{running}", queues=[NS(name="gpu-q")])
        ],
        queues=queues,
        pools=pools,
        max_workers=3,
        enable_monitor=False,
    )
    scaler.tick()
    # The GPU pool is full, the TPU pool still gets its worker in the same tick.
    full = _action(scaler, "POOL_FULL", "gpu-q")
    assert full is not None and "max_workers 1" in full.detail
    cli.create_session.assert_called_once()
    assert cli.create_session.call_args.args[1] == "V5E1"


def test_global_cap_still_applies_above_pool_caps(tmp_path: Path) -> None:
    clock = Clock()
    pools = [PoolConfig("gpu", ["gpu-q"], ["L4"], max_workers=5)]
    queues = [_queue("gpu-q", [_entry(clock, "g1", 30), _entry(clock, "g2", 30)])]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session("cml-colab-l4-run01")],
        workers=[
            _worker(
                clock,
                worker_id="cml-colab:gpu:L4:cml-colab-l4-run01",
                queues=[NS(name="gpu-q")],
            )
        ],
        queues=queues,
        pools=pools,
        max_workers=1,
        enable_monitor=False,
    )
    scaler.tick()
    assert _action(scaler, "POOL_FULL", "gpu-q") is None
    cli.create_session.assert_not_called()


def test_session_without_pool_record_is_adopted_into_its_pool(tmp_path: Path) -> None:
    clock = Clock()
    pools = [PoolConfig("gpu", ["gpu-q"], ["L4"], max_workers=1)]
    queues = [_queue("gpu-q", [_entry(clock, "g1", 30), _entry(clock, "g2", 30)])]
    old = "cml-colab-l4-old01"
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(old)],
        workers=[_worker(clock, worker_id=f"cml-colab:gpu:L4:{old}", queues=[NS(name="gpu-q")])],
        queues=queues,
        pools=pools,
        max_workers=3,
        enable_monitor=False,
    )
    # State left by an older release: the session is known, its pool is not.
    scaler.state.sessions[old] = {"tier": "L4"}
    scaler.tick()
    assert scaler.state.sessions[old]["pool"] == "gpu"
    assert _action(scaler, "POOL_FULL", "gpu-q") is not None


def test_pool_idle_timeout_and_keep_warm(tmp_path: Path) -> None:
    clock = Clock()
    warm, drain = "cml-colab-l4-warm01", "cml-colab-t4-drain01"
    workers = [
        _worker(clock, worker_id=f"cml-colab:gpu:L4:{warm}", queues=[NS(name="warm-q")]),
        _worker(clock, worker_id=f"cml-colab:gpu:T4:{drain}", queues=[NS(name="drain-q")]),
    ]
    pools = [
        PoolConfig("warm", ["warm-q"], ["L4"], idle_timeout_minutes=0),
        PoolConfig("drain", ["drain-q"], ["T4"], idle_timeout_minutes=2),
    ]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(warm), _session(drain, "T4")],
        workers=workers,
        queues=[_queue("warm-q"), _queue("drain-q")],
        pools=pools,
        idle_timeout_minutes=15,
        enable_monitor=False,
    )
    scaler.tick()
    assert scaler._keep_warm(warm) and not scaler._keep_warm(drain)
    assert scaler._idle_timeout_seconds(warm) == 0
    assert scaler._idle_timeout_seconds(drain) == 120
    clock.advance(3 * 60)
    for worker in workers:
        worker.last_report_time = _aware(clock, 5)
    scaler.tick()
    stopped = {call.args[0] for call in cli.stop_session.call_args_list}
    assert stopped == {drain}


def test_extra_queues_let_a_worker_cover_another_pools_work(tmp_path: Path) -> None:
    clock = Clock()
    idle = "cml-colab-l4-idle01"
    pools = [
        PoolConfig("mid", ["mid-q"], ["L4"], extra_queues=["low-q"]),
        PoolConfig("low", ["low-q"], ["T4"]),
    ]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(idle)],
        workers=[
            _worker(
                clock,
                worker_id=f"cml-colab:gpu:L4:{idle}",
                queues=[NS(name="mid-q"), NS(name="low-q")],
            )
        ],
        queues=[_queue("low-q", [_entry(clock, "low-1", 30)])],
        pools=pools,
        enable_monitor=False,
    )
    scaler.tick()
    # The idle L4 worker listens to low-q, so no T4 is started for that task.
    cli.create_session.assert_not_called()
    assert _action(scaler, "SPIN_UP", "low-q") is None

    # A fresh worker of the mid pool listens to its own and its extra queues.
    resource = scaler._spin_up_resource(["L4"], scaler.config.pool_by_name("mid"))
    assert resource["tier_queues"] == {"L4": ["mid-q", "low-q"]}
    assert resource["queues"] == ["mid-q", "low-q"]
    assert resource["pool_name"] == "mid"
    assert resource["tier_limits"] == {}
    assert resource["max_account_gpu"] is None
    assert resource["max_account_tpu"] == 1


def test_lane_backoff_is_independent_per_pool(tmp_path: Path) -> None:
    clock = Clock()
    queues = [
        _queue("gpu-q", [_entry(clock, "g1", 30)]),
        _queue("tpu-q", [_entry(clock, "t1", 30)]),
    ]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        queues=queues,
        pools=GPU_POOLS,
        spin_up_cooldown_seconds=600,
        enable_monitor=False,
    )
    # The GPU pool failed a moment ago; the TPU pool is untouched.
    scaler.state.lane_backoff["gpu"] = {
        "last_spin_attempt_at": clock.t - 10,
        "consecutive_alloc_failures": 1,
        "last_attempt_transient": False,
    }
    scaler.tick()
    assert _action(scaler, "SKIP_COOLDOWN", "gpu-q") is not None
    assert "SPIN_UP" in _kinds(scaler)
    assert cli.create_session.call_args.args[1] == "V5E1"
    # The attempt is booked on the TPU pool's own lane.
    assert scaler.state.lane_backoff["tpu"]["last_spin_attempt_at"] == clock.t
    assert scaler.state.lane_backoff["gpu"]["last_spin_attempt_at"] == clock.t - 10


def test_tier_and_pool_balance_floors_filter_tiers(tmp_path: Path) -> None:
    clock = Clock()
    pools = [PoolConfig("high", ["high-q"], ["G4", "A100", "H100"], min_cu_balance=120)]
    scaler, _cli, _api = make_scaler(
        tmp_path,
        clock,
        queues=[_queue("high-q", [_entry(clock, "h1", 30)])],
        pools=pools,
        min_cu_balance=10,
        tier_min_cu_balance={"H100": 300},
        enable_monitor=False,
    )
    high = scaler.config.pool_by_name("high")
    assert scaler.config.effective_min_cu_balance("H100", high) == 300
    assert scaler.config.effective_min_cu_balance("G4", high) == 120
    assert scaler.config.effective_min_cu_balance("G4") == 10

    scaler.state.last_usage = {"balance": 150.0, "usage_rate": 1.0, "fetched_at": clock.t}
    kept, guard = scaler._apply_balance_guard("high-q", ["G4", "A100", "H100"], high)
    assert guard is None and kept == ["G4", "A100"]

    # The pool floor alone is enough to block every tier.
    scaler.state.last_usage["balance"] = 100.0
    kept, guard = scaler._apply_balance_guard("high-q", ["G4", "A100", "H100"], high)
    assert kept == [] and guard is not None and guard.kind == "SKIP_LOW_BALANCE"

    # An unrelated queue with no pool keeps only the global floor.
    scaler.state.last_usage["balance"] = 100.0
    kept, _guard = scaler._apply_balance_guard("other", ["G4"], None)
    assert kept == ["G4"]


def test_sync_spin_up_records_the_pool_in_state(tmp_path: Path) -> None:
    clock = Clock()
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        queues=[_queue("gpu-q", [_entry(clock, "g1", 30)])],
        pools=[PoolConfig("gpu", ["gpu-q"], ["L4"])],
        enable_monitor=False,
    )
    scaler.tick()
    assert _kinds(scaler) == ["SPIN_UP"]
    (name,) = scaler.state.booting
    assert scaler.state.booting[name]["pool"] == "gpu"
    assert scaler.state.sessions[name]["pool"] == "gpu"


def test_upgrade_worker_watches_the_upgrade_queue_and_the_tier_pools(tmp_path: Path) -> None:
    clock = Clock()
    source = "cml-colab-t4-src01"
    pools = [
        PoolConfig("mid", ["mid-q"], ["L4"], extra_queues=["low-q"]),
        PoolConfig("low", ["low-q"], ["T4"]),
        PoolConfig("tpu", ["tpu-q"], ["V5E1"]),
    ]
    scaler, cli, api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(source, "T4")],
        workers=[
            _worker(
                clock,
                worker_id=f"cml-colab:gpu:T4:{source}",
                task=NS(id="t4-task"),
                queues=[NS(name="low-q")],
            )
        ],
        queues=[_queue("low-q", [_entry(clock, "t4-task", 300)])],
        pools=pools,
        enable_gpu_upgrade=True,
        upgrade_queue="upgrade-q",
        upgrade_from_tiers=["T4"],
        upgrade_to_tiers=["L4"],
        enable_monitor=False,
    )
    seen: dict[str, object] = {}

    def spin_up(resource: dict, worker_prefix: str, queue_name: str, task_id: str) -> str:
        seen["resource"] = resource
        return "cml-colab-l4-new001"

    scaler.driver.spin_up_worker = spin_up  # type: ignore[method-assign]
    scaler.state.task_observations[source] = {
        "task_id": "t4-task",
        "task_started_at": clock.t - 600,
    }
    api.tasks.get_by_id.return_value = NS(id="t4-task", tags=["migratable"], status="in_progress")
    scaler.tick()
    resource = seen["resource"]
    assert resource["tier_queues"] == {"L4": ["upgrade-q", "mid-q", "low-q"]}
    assert resource["queues"] == ["upgrade-q", "mid-q", "low-q"]
    assert resource["pool_name"] == "mid"
    assert resource["tier_min_cu_balance"] == {"L4": 0.0}
    (record,) = scaler.state.booting.values()
    assert record["pool"] == "mid"


def test_doctor_describes_pools_and_limits() -> None:
    pool = PoolConfig(
        "gpu",
        ["gpu-q", "gpu-q2"],
        ["L4", "T4"],
        extra_queues=["low-q"],
        max_workers=2,
        idle_timeout_minutes=0,
        min_cu_balance=5,
    )
    line = describe_pool(pool)
    assert line == (
        "queues gpu-q,gpu-q2; tiers L4,T4; extra low-q; max_workers 2; idle keep-warm min; min 5 CU"
    )
    assert describe_pool(PoolConfig("tpu", ["tpu-q"], ["V5E1"], idle_timeout_minutes=5)) == (
        "queues tpu-q; tiers V5E1; idle 5 min"
    )
    assert describe_limits(ColabAccountConfig("a")) == "no concurrency caps"
    assert describe_limits(ColabAccountConfig("a", max_gpu=4, max_tpu=None)) == "max_gpu 4"
    assert describe_limits(ColabAccountConfig("a", tier_limits={"L4": 2, "A100": 1})) == (
        "tiers A100=1,L4=2"
    )
    assert describe_limits(ColabAccountConfig("a", max_gpu=0, max_tpu=0)) == "max_gpu 0, max_tpu 0"


def test_warm_pool_survives_the_global_timeout_after_restart(tmp_path: Path) -> None:
    # Keep-warm is a property of the pool: a session adopted without a pool
    # record inherits it from the queues its worker listens to.
    clock = Clock()
    name = "cml-colab-l4-keep02"
    worker = _worker(
        clock, worker_id=f"cml-colab:gpu:L4:{name}", queues=[NS(name="warm-q")], report_age=5
    )
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(name)],
        workers=[worker],
        queues=[_queue("warm-q")],
        pools=[PoolConfig("warm", ["warm-q"], ["L4"], idle_timeout_minutes=0)],
        idle_timeout_minutes=1,
        enable_monitor=False,
    )
    scaler.tick()
    clock.advance(30 * 60)
    worker.last_report_time = _aware(clock, 5)
    scaler.state.sessions[name]["idle_since"] = clock.t - 30 * 60
    scaler.tick()
    cli.stop_session.assert_not_called()
    assert scaler.state.sessions[name]["pool"] == "warm"


def test_shared_tier_worker_is_adopted_by_the_pool_of_its_first_queue(tmp_path: Path) -> None:
    # Two pools offer L4. A worker of pool a also drains q-b, so neither the
    # queue owners nor the tier names a single pool; its first queue does.
    clock = Clock()
    name = "cml-colab-l4-share01"
    pools = [
        PoolConfig("a", ["q-a"], ["L4"], extra_queues=["q-b"]),
        PoolConfig("b", ["q-b"], ["L4", "T4"]),
    ]
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        sessions=[_session(name)],
        workers=[
            _worker(
                clock, worker_id=f"cml-colab:gpu:L4:{name}", queues=[NS(name="q-a"), NS(name="q-b")]
            )
        ],
        queues=[_queue("q-a"), _queue("q-b")],
        pools=pools,
        upgrade_queue="upgrade-q",
        enable_monitor=False,
    )
    assert scaler._pool_name_for(["q-b", "q-a"], "L4") == "b"
    # The upgrade queue is skipped; a single L4 owner still wins for upgrades.
    scaler.config.enable_gpu_upgrade = True
    assert scaler._pool_name_for(["upgrade-q", "q-a", "q-b"], "L4") == "a"
    pools[1].tiers = ["T4"]
    assert scaler._pool_name_for(["upgrade-q", "q-a"], "L4") == "a"
    # Without queues only a single tier owner can name the pool.
    pools[1].tiers = ["L4", "T4"]
    assert scaler._pool_name_for([], "L4") is None
    scaler.tick()
    assert scaler.state.sessions[name]["pool"] == "a"


def test_second_queue_in_one_lane_waits_for_the_next_tick(tmp_path: Path) -> None:
    # One dry-run plan per lane: a second queue must not trigger a duplicate
    # allocation attempt even while the global pool still has free slots.
    clock = Clock()
    scaler, cli, _api = make_scaler(
        tmp_path,
        clock,
        queues=[
            _queue("q-a", [_entry(clock, "task-a", 30)]),
            _queue("q-b", [_entry(clock, "task-b", 30)]),
        ],
        pools=[PoolConfig("main", ["q-a", "q-b"], ["L4", "T4"])],
        max_workers=2,
        enable_monitor=False,
    )
    scaler.dry_run = True
    scaler.tick()
    planned = _action(scaler, "WOULD_SPIN_UP", "q-a")
    skipped = _action(scaler, "SKIP_COOLDOWN", "q-b")
    assert planned is not None
    assert skipped is not None and "already handled this tick" in skipped.detail
    cli.create_session.assert_not_called()
