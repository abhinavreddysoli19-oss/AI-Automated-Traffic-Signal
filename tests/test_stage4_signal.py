"""Unit & scenario tests for Stage 4 intelligent traffic signal control."""

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.density_estimator import DensityEstimator, LaneDensity
from src.detector import Detection, DetectionResult
from src.lane_counter import LaneCounter
from src.signal_controller import SignalController, draw_signal_panel
from src.traffic_analyzer import TrafficAnalyzer, analyze_video
from src.signal_controller import SignalSnapshot
from app import build_fairness_monitoring_rows, count_anti_starvation_interventions


def _densities(pcu_map: dict[str, float]) -> dict[str, LaneDensity]:
    """Build LaneDensity objects from a lane->PCU mapping for scenario tests."""
    estimator = DensityEstimator()
    return {
        name: LaneDensity(
            lane_name=name,
            vehicle_count=int(round(pcu)),
            counts_by_class={},
            pcu_score=pcu,
            density_level=estimator.classify_density(pcu),
        )
        for name, pcu in pcu_map.items()
    }


def test_fairness_monitoring_uses_actual_snapshot_and_history() -> None:
    snapshot = SignalSnapshot(
        active_lane="North",
        phase="GREEN",
        remaining_seconds=12.0,
        assigned_green_seconds=20.0,
        lane_states={"North": "GREEN", "East": "RED", "South": "RED", "West": "RED"},
        skipped_cycles={"North": 0, "East": 3, "South": 1, "West": 2},
        mode="adaptive",
        cycle_count=4,
        selection_reason="Starvation Prevention (waited 3 turns)",
        emergency_lane=None,
        emergency_status="INACTIVE",
        emergency_source="none",
    )
    history = [
        {
            "junction_id": "JUNCTION-1",
            "Green Lane": "East",
            "timestamp": "2026-12-20T10:00:00+00:00",
            "Reason": "Highest Demand (PCU 8.0)",
        },
        {
            "junction_id": "JUNCTION-1",
            "Green Lane": "North",
            "timestamp": "2026-12-20T10:00:30+00:00",
            "Reason": "Starvation Prevention (waited 3 turns)",
        },
    ]

    rows = build_fairness_monitoring_rows(snapshot, history, "JUNCTION-1")
    east = next(row for row in rows if row["Lane"] == "East")

    assert east["Skipped cycles"] == 3
    assert east["Longest waiting lane"] == "YES"
    assert east["Last green timestamp (UTC)"] == "2026-12-20T10:00:00+00:00"
    assert count_anti_starvation_interventions(history, "JUNCTION-1") == 1


def test_snapshot_exposes_explainable_decision_values() -> None:
    controller = SignalController(
        lane_names=["North", "East", "South", "West"],
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=1.8,
        yellow_seconds=3,
        all_red_seconds=1,
        max_skipped_cycles=2,
        mode="adaptive",
    )
    snapshot = controller.initialize_from_densities(
        _densities({"North": 18.0, "East": 7.0, "South": 3.0, "West": 1.0}),
    )

    assert snapshot.selection_reason
    assert snapshot.assigned_green_seconds >= 10
    assert snapshot.active_lane in snapshot.lane_states
    assert set(snapshot.skipped_cycles) == {"North", "East", "South", "West"}
    assert snapshot.emergency_status == "INACTIVE"


def test_dynamic_green_duration_clamping() -> None:
    """Green time scales with PCU and strictly respects min and max bounds."""
    ctrl = SignalController(
        lane_names=["North", "East", "South", "West"],
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=2.0,
    )
    assert ctrl.compute_green_duration(0.0) == 10.0   # min bound
    assert ctrl.compute_green_duration(7.5) == 25.0   # 10 + 15
    assert ctrl.compute_green_duration(50.0) == 60.0  # max bound


def test_selects_highest_demand_lane_and_cycles_phases() -> None:
    """Controller starts on busiest lane and transitions GREEN -> YELLOW -> ALL_RED -> NEXT."""
    ctrl = SignalController(
        lane_names=["North", "East", "South", "West"],
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=2.0,
        yellow_seconds=3,
        all_red_seconds=1,
    )
    densities = _densities({"North": 2.0, "East": 15.0, "South": 8.0, "West": 1.0})

    # Step 0s initializes with highest demand -> East (PCU 15 -> 40s green)
    snap = ctrl.step(0.0, densities)
    assert snap.active_lane == "East"
    assert snap.phase == "GREEN"
    assert snap.assigned_green_seconds == 40.0
    assert snap.lane_states == {
        "North": "RED",
        "East": "GREEN",
        "South": "RED",
        "West": "RED",
    }

    # Advance through remaining 40s green -> enters YELLOW
    snap = ctrl.step(40.0, densities)
    assert snap.active_lane == "East"
    assert snap.phase == "YELLOW"
    assert snap.lane_states["East"] == "YELLOW"
    assert snap.remaining_seconds == 3.0

    # Advance 3s yellow -> enters ALL_RED
    snap = ctrl.step(3.0, densities)
    assert snap.phase == "ALL_RED"
    assert all(state == "RED" for state in snap.lane_states.values())

    # Advance 1s all_red -> picks next busiest waiting lane: South (PCU 8 -> 26s green)
    snap = ctrl.step(1.0, densities)
    assert snap.active_lane == "South"
    assert snap.phase == "GREEN"
    assert snap.assigned_green_seconds == 26.0
    assert snap.cycle_count == 2


def test_starvation_prevention_guarantees_low_traffic_lane_turn() -> None:
    """A low-demand waiting lane must get GREEN once skipped_cycles hits max_skipped_cycles."""
    ctrl = SignalController(
        lane_names=["North", "East", "South", "West"],
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=1.0,
        yellow_seconds=2,
        all_red_seconds=1,
        max_skipped_cycles=3,
    )
    # North & East are very busy; West has 1 motorcycle (0.5 PCU); South is empty
    densities = _densities({"North": 20.0, "East": 18.0, "South": 0.0, "West": 0.5})

    served_lanes: list[str] = []
    reasons: list[str] = []
    snap = ctrl.step(0.0, densities)
    served_lanes.append(snap.active_lane)
    reasons.append(snap.selection_reason)

    for _ in range(4):
        # Advance full active phase (green + yellow + all_red)
        full_cycle_time = snap.remaining_seconds + ctrl.yellow_seconds + ctrl.all_red_seconds
        snap = ctrl.step(full_cycle_time, densities)
        served_lanes.append(snap.active_lane)
        reasons.append(snap.selection_reason)

    assert "West" in served_lanes
    assert served_lanes == ["North", "East", "North", "West", "North"]
    assert "Starvation Prevention" in reasons[3]


def test_all_empty_lanes_rotate_round_robin() -> None:
    """When all lanes have zero traffic, controller rotates fairly with min_green."""
    ctrl = SignalController(
        lane_names=["North", "East", "South"],
        min_green_seconds=10,
        max_green_seconds=40,
        yellow_seconds=0,
        all_red_seconds=0,
    )
    empty = _densities({"North": 0.0, "East": 0.0, "South": 0.0})

    order = [ctrl.step(0.0, empty).active_lane]
    for _ in range(3):
        snap = ctrl.step(10.0, empty)
        order.append(snap.active_lane)
        assert snap.assigned_green_seconds == 10.0

    assert order == ["North", "East", "South", "North"]


def test_fixed_mode_comparison_ignores_density() -> None:
    """Fixed mode uses fixed_timer_seconds and strict round-robin order."""
    ctrl = SignalController(
        lane_names=["North", "East"],
        fixed_timer_seconds=30,
        yellow_seconds=3,
        all_red_seconds=0,
        mode="fixed",
    )
    skewed = _densities({"North": 0.0, "East": 25.0})

    snap = ctrl.step(0.0, skewed)
    assert snap.active_lane == "North"
    assert snap.assigned_green_seconds == 30.0
    snap = ctrl.step(33.0, skewed)
    assert snap.active_lane == "East"
    assert snap.assigned_green_seconds == 30.0


def test_stage1_to_4_full_integration_on_video(tmp_path: Path) -> None:
    """Full Stage 1-4 pipeline renders signal panel and cycles lanes across video frames."""
    input_video = tmp_path / "stage4_test.mp4"
    output_video = tmp_path / "stage4_out.mp4"

    writer = cv2.VideoWriter(
        str(input_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 480),
    )
    for _ in range(15):
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()

    lanes = {
        "North": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
        "East": [[0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5]],
    }
    mock_detector = MagicMock()
    mock_detector.detect.return_value = DetectionResult(
        detections=[
            Detection(2, "car", 0.9, (80, 60, 140, 120), (110, 120)),       # North (1.0)
            Detection(7, "truck", 0.9, (400, 60, 500, 140), (450, 140)),    # East (3.0)
        ],
        counts_by_class={"car": 1, "motorcycle": 0, "bus": 0, "truck": 1},
        total_count=2,
    )
    mock_detector.annotate_frame.side_effect = lambda frame, res, show_hud=False: frame.copy()

    controller = SignalController(
        lane_names=["North", "East"],
        min_green_seconds=10,
        max_green_seconds=30,
        base_green_seconds=10,
        seconds_per_pcu=2.0,
        yellow_seconds=2,
        all_red_seconds=1,
    )
    analyzer = TrafficAnalyzer(
        detector=mock_detector,
        lane_counter=LaneCounter(lanes=lanes),
        density_estimator=DensityEstimator(),
        signal_controller=controller,
    )

    # 15 frames @ 10 fps = 1.5s video; time_scale=15 -> 22.5s simulated (>16s+2s+1s cycle!)
    summary = analyze_video(
        video_path=input_video,
        analyzer=analyzer,
        resize_width=640,
        frame_skip=1,
        display=False,
        output_path=output_video,
        signal_time_scale=15.0,
    )

    assert summary["frames_processed"] == 15
    assert len(summary["signal_cycles"]) >= 2
    assert summary["signal_cycles"][0][1] == "East"
    assert summary["signal_cycles"][1][1] == "North"
    assert output_video.exists()
    assert output_video.stat().st_size > 0


def test_invalid_signal_controller_arguments() -> None:
    """Invalid bounds, empty lanes, or unknown mode should raise ValueError."""
    with pytest.raises(ValueError):
        SignalController(lane_names=[])
    with pytest.raises(ValueError):
        SignalController(lane_names=["North"], min_green_seconds=30, max_green_seconds=10)
    with pytest.raises(ValueError):
        SignalController(lane_names=["North"], mode="invalid")
