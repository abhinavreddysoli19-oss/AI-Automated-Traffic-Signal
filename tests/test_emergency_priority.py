"""Tests for externally supplied emergency inputs and safe corridor priority."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.density_estimator import DensityEstimator, LaneDensity
from src.detector import DetectionResult
from src.emergency_detection import EmergencySignal
from src.lane_counter import LaneCounter
from src.signal_controller import SignalController, SignalSnapshot
from src.traffic_analyzer import TrafficAnalyzer


LANES = ["North", "East"]


def _densities() -> dict[str, LaneDensity]:
    return {
        lane: LaneDensity(
            lane_name=lane,
            vehicle_count=0,
            counts_by_class={},
            pcu_score=0.0,
            density_level="Low",
        )
        for lane in LANES
    }


def _controller(
    emergency_timeout_seconds: float = 10,
    emergency_recovery_seconds: float = 2,
) -> SignalController:
    return SignalController(
        lane_names=LANES,
        min_green_seconds=2,
        max_green_seconds=10,
        base_green_seconds=2,
        yellow_seconds=1,
        all_red_seconds=1,
        emergency_timeout_seconds=emergency_timeout_seconds,
        emergency_recovery_seconds=emergency_recovery_seconds,
    )


def _assert_no_conflicting_greens(snapshot: SignalSnapshot) -> None:
    assert sum(state == "GREEN" for state in snapshot.lane_states.values()) <= 1


def test_emergency_input_validation_and_analyzer_handling() -> None:
    with pytest.raises(ValueError, match="lane_name"):
        EmergencySignal(active=True)
    with pytest.raises(ValueError, match="source"):
        EmergencySignal(active=True, lane_name="North", source="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timezone-aware"):
        EmergencySignal(
            active=True,
            lane_name="North",
            timestamp=datetime.now(),
        )

    detector = MagicMock()
    detector.detect.return_value = DetectionResult(
        detections=[],
        counts_by_class={"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
        total_count=0,
    )
    analyzer = TrafficAnalyzer(
        detector=detector,
        lane_counter=LaneCounter(
            lanes={
                "North": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
                "East": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]],
            }
        ),
        density_estimator=DensityEstimator(),
        signal_controller=_controller(),
        emergency_enabled=True,
    )
    analysis = analyzer.analyze_frame(
        np.zeros((100, 100, 3), dtype=np.uint8),
        emergency_input=EmergencySignal(active=True, lane_name="East"),
    )

    assert analysis.signal_snapshot is not None
    assert analysis.signal_snapshot.phase == "YELLOW"
    assert analysis.signal_snapshot.emergency_lane == "East"
    assert analysis.emergency_source == "external"
    assert analysis.emergency_events
    assert all(event.junction_id == "JUNCTION-1" for event in analysis.emergency_events)
    record = analysis.emergency_events[0].to_record()
    assert record["timestamp"]
    assert record["junction_id"] == "JUNCTION-1"
    assert record["priority_lane"] == "East"
    assert record["signal_action"] == "priority_requested"


def test_emergency_priority_completes_yellow_and_all_red_before_green() -> None:
    controller = _controller()
    densities = _densities()
    controller.step(0, densities)

    signal = EmergencySignal(active=True, lane_name="East")
    snapshot = controller.step(0, densities, signal)
    assert snapshot.phase == "YELLOW"
    assert snapshot.lane_states == {"North": "YELLOW", "East": "RED"}
    _assert_no_conflicting_greens(snapshot)

    snapshot = controller.step(1, densities, signal)
    assert snapshot.phase == "ALL_RED"
    assert snapshot.lane_states == {"North": "RED", "East": "RED"}

    snapshot = controller.step(1, densities, signal)
    assert snapshot.phase == "GREEN"
    assert snapshot.active_lane == "East"
    assert snapshot.lane_states == {"North": "RED", "East": "GREEN"}
    _assert_no_conflicting_greens(snapshot)

    events = controller.drain_emergency_events()
    actions = [event.signal_action for event in events]
    assert actions.index("yellow_clearance_started") < actions.index(
        "all_red_clearance_started"
    ) < actions.index("emergency_green_granted")


def test_repeated_same_lane_input_does_not_restart_clearance() -> None:
    controller = _controller()
    densities = _densities()
    controller.step(0, densities)
    signal = EmergencySignal(active=True, lane_name="East")

    first = controller.step(0, densities, signal)
    assert first.phase == "YELLOW"
    next_snapshot = controller.step(0.4, densities, signal)
    assert next_snapshot.phase == "YELLOW"
    assert next_snapshot.remaining_seconds == pytest.approx(0.6)

    controller.step(0.6, densities, signal)
    events = controller.drain_emergency_events()
    assert sum(event.signal_action == "yellow_clearance_started" for event in events) == 1


def test_clear_input_recovers_through_yellow_and_all_red() -> None:
    controller = _controller(emergency_recovery_seconds=2)
    densities = _densities()
    controller.step(0, densities)
    active = EmergencySignal(active=True, lane_name="East")
    controller.step(0, densities, active)
    controller.step(1, densities, active)
    snapshot = controller.step(1, densities, active)
    assert snapshot.active_lane == "East"

    cleared = EmergencySignal(active=False, source="external")
    snapshot = controller.step(0, densities, cleared)
    assert snapshot.phase == "GREEN"
    assert snapshot.emergency_status == "RECOVERING"
    assert snapshot.active_lane == "East"

    snapshot = controller.step(2, densities, cleared)
    assert snapshot.phase == "YELLOW"
    _assert_no_conflicting_greens(snapshot)
    snapshot = controller.step(1, densities, cleared)
    assert snapshot.phase == "ALL_RED"
    snapshot = controller.step(1, densities, cleared)
    assert snapshot.phase == "GREEN"
    assert snapshot.active_lane == "North"
    assert snapshot.emergency_status == "INACTIVE"
    _assert_no_conflicting_greens(snapshot)


def test_timeout_and_lost_input_use_safe_recovery() -> None:
    controller = _controller(emergency_timeout_seconds=4, emergency_recovery_seconds=1)
    densities = _densities()
    controller.step(0, densities)
    signal = EmergencySignal(active=True, lane_name="East")
    controller.step(0, densities, signal)
    controller.step(1, densities, signal)
    controller.step(1, densities, signal)
    snapshot = controller.step(2, densities, signal)
    assert snapshot.phase == "GREEN"
    assert snapshot.active_lane == "East"
    assert snapshot.emergency_status == "RECOVERING"
    _assert_no_conflicting_greens(snapshot)

    snapshot = controller.step(1, densities)
    assert snapshot.phase == "YELLOW"
    snapshot = controller.step(1, densities)
    assert snapshot.phase == "ALL_RED"
    assert any(
        event.status == "TIMED_OUT" and event.signal_action == "emergency_timeout"
        for event in controller.drain_emergency_events()
    )


def test_lost_input_after_priority_green_recovers_through_clearance() -> None:
    controller = _controller()
    densities = _densities()
    controller.step(0, densities)
    signal = EmergencySignal(active=True, lane_name="East")
    controller.step(0, densities, signal)
    controller.step(1, densities, signal)
    controller.step(1, densities, signal)

    snapshot = controller.step(0, densities)
    assert snapshot.emergency_status == "RECOVERING"
    assert snapshot.active_lane == "East"
    events = controller.drain_emergency_events()
    assert any(event.signal_action == "input_lost_priority_released" for event in events)

    snapshot = controller.step(2, densities)
    assert snapshot.phase == "YELLOW"
    snapshot = controller.step(1, densities)
    assert snapshot.phase == "ALL_RED"
    snapshot = controller.step(1, densities)
    assert snapshot.active_lane == "North"
    assert snapshot.phase == "GREEN"
    _assert_no_conflicting_greens(snapshot)


def test_expired_unknown_lane_and_unsafe_clearance_are_rejected() -> None:
    controller = _controller()
    densities = _densities()
    controller.step(0, densities)

    expired = EmergencySignal(
        active=True,
        lane_name="East",
        timestamp=datetime.now(timezone.utc) - timedelta(seconds=30),
    )
    snapshot = controller.step(0, densities, expired)
    assert snapshot.phase == "GREEN"
    assert snapshot.emergency_status == "INACTIVE"
    assert any(event.status == "EXPIRED" for event in controller.drain_emergency_events())

    unknown_lane = EmergencySignal(active=True, lane_name="Unknown")
    snapshot = controller.step(0, densities, unknown_lane)
    assert snapshot.phase == "GREEN"
    assert snapshot.emergency_status == "INACTIVE"
    assert any(event.status == "INVALID" for event in controller.drain_emergency_events())

    snapshot = controller.step(0, densities, "not-an-emergency")  # type: ignore[arg-type]
    assert snapshot.phase == "GREEN"
    assert snapshot.active_lane == "North"
    assert any(event.status == "INVALID" for event in controller.drain_emergency_events())

    no_clearance = SignalController(
        lane_names=LANES,
        min_green_seconds=2,
        max_green_seconds=10,
        yellow_seconds=1,
        all_red_seconds=0,
    )
    no_clearance.step(0, densities)
    snapshot = no_clearance.step(
        0, densities, EmergencySignal(active=True, lane_name="East")
    )
    assert snapshot.phase == "GREEN"
    assert snapshot.active_lane == "North"
    assert snapshot.emergency_status == "INACTIVE"
    assert any(event.status == "REJECTED" for event in no_clearance.drain_emergency_events())


def test_disabled_analyzer_does_not_grant_emergency_priority() -> None:
    detector = MagicMock()
    detector.detect.return_value = DetectionResult(
        detections=[],
        counts_by_class={"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
        total_count=0,
    )
    controller = _controller()
    analyzer = TrafficAnalyzer(
        detector=detector,
        lane_counter=LaneCounter(
            lanes={
                "North": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
                "East": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]],
            }
        ),
        density_estimator=DensityEstimator(),
        signal_controller=controller,
        emergency_enabled=False,
    )

    analysis = analyzer.analyze_frame(
        np.zeros((100, 100, 3), dtype=np.uint8),
        emergency_input=EmergencySignal(active=True, lane_name="East"),
    )
    assert analysis.emergency_status == "DISABLED"
    assert analysis.signal_snapshot is not None
    assert analysis.signal_snapshot.active_lane == "North"
    assert any(event.status == "DISABLED" for event in analysis.emergency_events)
