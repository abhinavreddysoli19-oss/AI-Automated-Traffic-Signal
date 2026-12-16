"""Phase 4 multi-junction coordination and isolation tests."""

from datetime import datetime, timedelta, timezone

import pytest

from src.density_estimator import DensityEstimator, LaneDensity
from src.emergency_detection import EmergencySignal
from src.junction_coordinator import (
    EmergencyArrivalUpdate,
    EmergencyRoute,
    JunctionCommunicationBus,
    JunctionConfig,
    JunctionCoordinator,
    JunctionManager,
    RoadConnection,
    load_junction_configs,
    load_road_connections,
)
from src.signal_controller import SignalController


LANES = ("North", "East", "South", "West")


def _density(lane_name: str, pcu: float) -> LaneDensity:
    estimator = DensityEstimator()
    return LaneDensity(
        lane_name=lane_name,
        vehicle_count=int(round(pcu)),
        counts_by_class={},
        pcu_score=pcu,
        density_level=estimator.classify_density(pcu),
    )


def _densities(pcu_by_lane: dict[str, float]) -> dict[str, LaneDensity]:
    return {
        lane_name: _density(lane_name, pcu_by_lane[lane_name])
        for lane_name in pcu_by_lane
    }


def _controller(junction_id: str) -> SignalController:
    return SignalController(
        lane_names=list(LANES),
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=1.8,
        yellow_seconds=3,
        all_red_seconds=1,
        junction_id=junction_id,
    )


def _three_configs() -> dict[str, JunctionConfig]:
    polygons = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    return {
        junction_id: JunctionConfig(
            junction_id=junction_id,
            lanes={lane: polygons for lane in LANES},
        )
        for junction_id in ("JUNCTION-1", "JUNCTION-2", "JUNCTION-3")
    }


def test_loads_three_junctions_and_validates_connections() -> None:
    configs = _three_configs()
    raw = {
        "junctions": {
            junction_id: {
                "lanes": config.lanes,
                "signal": {},
                "prediction": {},
                "emergency": {},
            }
            for junction_id, config in configs.items()
        },
        "road_connections": [
            {
                "from_junction": "JUNCTION-1",
                "from_lane": "East",
                "to_junction": "JUNCTION-2",
                "to_lane": "North",
                "capacity_pcu": 25,
                "max_age_seconds": 10,
            }
        ],
    }

    loaded = load_junction_configs(raw)
    connections = load_road_connections(raw, loaded)

    assert set(loaded) == {"JUNCTION-1", "JUNCTION-2", "JUNCTION-3"}
    assert len(connections) == 1


def test_legacy_configuration_still_produces_one_junction() -> None:
    legacy = {
        "lanes": {"North": [[0, 0], [1, 0], [1, 1]]},
        "signal": {"min_green_seconds": 10},
        "prediction": {"enabled": True},
        "emergency": {"junction_id": "JUNCTION-1"},
    }

    loaded = load_junction_configs(legacy)

    assert list(loaded) == ["JUNCTION-1"]
    assert list(loaded["JUNCTION-1"].lanes) == ["North"]


def test_invalid_road_connection_is_rejected_clearly() -> None:
    configs = _three_configs()
    raw = {
        "junctions": {
            junction_id: {"lanes": config.lanes}
            for junction_id, config in configs.items()
        },
        "road_connections": [
            {
                "from_junction": "JUNCTION-1",
                "from_lane": "Unknown",
                "to_junction": "JUNCTION-2",
                "to_lane": "North",
                "capacity_pcu": 25,
            }
        ],
    }
    loaded = load_junction_configs(raw)
    with pytest.raises(ValueError, match="unknown from_lane"):
        load_road_connections(raw, loaded)


def test_independent_junction_controllers_do_not_share_state() -> None:
    from src.junction_coordinator import JunctionRuntime

    controller_1 = _controller("JUNCTION-1")
    controller_2 = _controller("JUNCTION-2")
    runtime_1 = JunctionRuntime("JUNCTION-1", controller_1)
    runtime_2 = JunctionRuntime("JUNCTION-2", controller_2)

    snapshot_1, _ = runtime_1.step(
        0,
        _densities({"North": 20, "East": 1, "South": 0, "West": 0}),
    )
    snapshot_2, _ = runtime_2.step(
        0,
        _densities({"North": 0, "East": 1, "South": 20, "West": 0}),
    )

    assert snapshot_1.active_lane == "North"
    assert snapshot_2.active_lane == "South"
    assert controller_1 is not controller_2
    assert runtime_1.last_lane_densities is not runtime_2.last_lane_densities


def test_downstream_congestion_reduces_green_but_not_below_minimum() -> None:
    controller = _controller("JUNCTION-1")
    from src.junction_coordinator import CoordinationSnapshot

    context = {
        "East": CoordinationSnapshot(
            lane_name="East",
            downstream_junction_id="JUNCTION-2",
            downstream_lane="North",
            downstream_status="SEVERE",
            downstream_pcu=40,
            green_multiplier=0.5,
            reason="Severe downstream congestion",
        )
    }
    snapshot = controller.step(
        0,
        _densities({"North": 1, "East": 20, "South": 1, "West": 1}),
        coordination_context=context,
    )

    assert snapshot.active_lane == "East"
    assert snapshot.assigned_green_seconds >= 10
    assert snapshot.assigned_green_seconds == 23.0

    severe_low = controller.compute_green_duration(1)
    assert severe_low >= 10


def test_communication_is_fresh_by_timestamp_and_stale_is_safe() -> None:
    configs = _three_configs()
    bus = JunctionCommunicationBus()
    coordinator = JunctionCoordinator(configs, bus=bus)
    connection = RoadConnection(
        from_junction="JUNCTION-1",
        from_lane="East",
        to_junction="JUNCTION-2",
        to_lane="North",
        capacity_pcu=25,
        max_age_seconds=10,
    )
    coordinator.connections = (connection,)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    bus.publish(
        coordinator.publish(
            "JUNCTION-2",
            {"North": _density("North", 40)},
            {},
            None,
            timestamp=now,
        )
    )
    fresh = coordinator.coordination_for("JUNCTION-1", as_of=now)
    stale = coordinator.coordination_for(
        "JUNCTION-1",
        as_of=now + timedelta(seconds=11),
    )

    assert fresh["East"].downstream_status == "SEVERE"
    assert fresh["East"].green_multiplier == 0.5
    assert stale["East"].downstream_status == "STALE"
    assert stale["East"].green_multiplier == 1.0


def test_emergency_route_activates_one_junction_at_a_time_and_passes_on() -> None:
    configs = _three_configs()
    runtimes = {}
    for junction_id in configs:
        runtimes[junction_id] = __import__(
            "src.junction_coordinator", fromlist=["JunctionRuntime"]
        ).JunctionRuntime(junction_id, _controller(junction_id))
    manager = JunctionManager(configs, runtimes=runtimes)
    route = EmergencyRoute(
        route_id="ROUTE-A",
        junction_ids=("JUNCTION-1", "JUNCTION-2", "JUNCTION-3"),
        lane_names=("East", "North", "West"),
    )
    manager.add_route(route)
    densities = _densities({"North": 1, "East": 1, "South": 1, "West": 1})

    first = manager.step_all(
        {junction_id: densities for junction_id in configs},
        elapsed_seconds=0,
        observed_at=datetime.now(timezone.utc),
    )
    assert first["JUNCTION-1"].signal_snapshot.emergency_lane == "East"
    assert first["JUNCTION-2"].signal_snapshot.emergency_lane is None
    assert first["JUNCTION-3"].signal_snapshot.emergency_lane is None

    status = manager.apply_route_arrival(
        EmergencyArrivalUpdate(
            route_id="ROUTE-A",
            arrived_junction_id="JUNCTION-1",
            timestamp=datetime.now(timezone.utc),
        )
    )
    second = manager.step_all(
        {junction_id: densities for junction_id in configs},
        elapsed_seconds=0,
        observed_at=datetime.now(timezone.utc),
    )
    assert status.current_junction_id == "JUNCTION-2"
    assert second["JUNCTION-1"].signal_snapshot.emergency_lane is None
    assert second["JUNCTION-2"].signal_snapshot.emergency_lane == "North"
    assert second["JUNCTION-3"].signal_snapshot.emergency_lane is None


def test_ai_route_advances_only_on_validated_arrival_updates() -> None:
    from src.junction_coordinator import JunctionRuntime

    configs = _three_configs()
    runtimes = {
        junction_id: JunctionRuntime(junction_id, _controller(junction_id))
        for junction_id in configs
    }
    manager = JunctionManager(configs, runtimes=runtimes)
    route = EmergencyRoute(
        route_id="AI-AMBULANCE-1",
        junction_ids=("JUNCTION-1", "JUNCTION-2", "JUNCTION-3"),
        lane_names=("East", "North", "West"),
        source="ai_ambulance_detection",
    )
    manager.add_route(route)
    densities = _densities({"North": 1, "East": 1, "South": 1, "West": 1})

    initial = manager.step_all(
        {junction_id: densities for junction_id in configs},
        elapsed_seconds=5,
    )
    assert initial["JUNCTION-1"].signal_snapshot.emergency_lane == "East"
    assert initial["JUNCTION-2"].signal_snapshot.emergency_lane is None
    assert manager.routes.route_status(route.route_id).current_junction_id == "JUNCTION-1"

    manager.apply_route_arrival(
        EmergencyArrivalUpdate(
            route_id=route.route_id,
            arrived_junction_id="JUNCTION-1",
            timestamp=datetime.now(timezone.utc),
            source="ai_ambulance_detection",
        )
    )
    advanced = manager.step_all(
        {junction_id: densities for junction_id in configs},
        elapsed_seconds=0,
    )

    assert advanced["JUNCTION-1"].signal_snapshot.emergency_status == "RECOVERING"
    assert advanced["JUNCTION-2"].signal_snapshot.emergency_lane == "North"
    assert advanced["JUNCTION-2"].signal_snapshot.phase == "GREEN"
    assert advanced["JUNCTION-3"].signal_snapshot.emergency_lane is None


def test_one_junction_failure_does_not_stop_others() -> None:
    configs = _three_configs()
    from src.junction_coordinator import JunctionRuntime

    runtimes = {
        junction_id: JunctionRuntime(junction_id, _controller(junction_id))
        for junction_id in configs
    }

    def fail(*args, **kwargs):
        raise RuntimeError("simulated junction failure")

    runtimes["JUNCTION-2"].step = fail
    manager = JunctionManager(configs, runtimes=runtimes)
    densities = _densities({"North": 1, "East": 1, "South": 1, "West": 1})

    snapshots = manager.step_all(
        {junction_id: densities for junction_id in configs},
        elapsed_seconds=0,
        observed_at=datetime.now(timezone.utc),
    )

    assert snapshots["JUNCTION-1"].error is None
    assert snapshots["JUNCTION-2"].error == "simulated junction failure"
    assert snapshots["JUNCTION-3"].error is None
