"""Unit tests for Stage 3 lane mapping, PCU density estimation, and pipeline integration."""

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.density_estimator import DensityEstimator
from src.detector import Detection, DetectionResult
from src.lane_counter import LaneCounter
from src.traffic_analyzer import TrafficAnalyzer, analyze_video


def _sample_lanes() -> dict[str, list[list[float]]]:
    return {
        "North": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
        "East": [[0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5]],
    }


def _make_detection(label: str, bottom_center: tuple[int, int]) -> Detection:
    cx, y2 = bottom_center
    return Detection(
        class_id=2,
        label=label,
        confidence=0.90,
        bbox=(max(0, cx - 20), max(0, y2 - 40), cx + 20, y2),
        bottom_center=bottom_center,
    )


def test_lane_counter_assigns_detections_using_normalized_polygons() -> None:
    """Vehicles should be mapped into the correct normalized lane polygon without double counting."""
    counter = LaneCounter(lanes=_sample_lanes())
    result = DetectionResult(
        detections=[
            _make_detection("car", (100, 100)),         # North (x < 200, y < 150)
            _make_detection("motorcycle", (300, 100)),  # East (x > 200, y < 150)
            _make_detection("bus", (300, 260)),         # Outside both lanes
        ],
        counts_by_class={"car": 1, "motorcycle": 1, "bus": 1, "truck": 0},
        total_count=3,
    )

    stats, unassigned = counter.assign_detections(result, frame_shape=(300, 400, 3))

    assert stats["North"].vehicle_count == 1
    assert stats["North"].counts_by_class["car"] == 1
    assert stats["East"].vehicle_count == 1
    assert stats["East"].counts_by_class["motorcycle"] == 1
    assert len(unassigned) == 1
    assert unassigned[0].label == "bus"


def test_lane_counter_rejects_invalid_polygons() -> None:
    """Empty lane config or polygon with <3 points should raise ValueError."""
    with pytest.raises(ValueError):
        LaneCounter(lanes={})
    with pytest.raises(ValueError):
        LaneCounter(lanes={"North": [[0.1, 0.1], [0.5, 0.5]]})


def test_density_estimator_pcu_and_thresholds() -> None:
    """PCU scoring should reflect Indian vehicle weights and classify density tiers."""
    estimator = DensityEstimator(
        pcu_weights={"motorcycle": 0.5, "car": 1.0, "bus": 2.5, "truck": 3.0},
        thresholds={"low_max": 5.0, "moderate_max": 14.0, "high_max": 25.0},
    )

    counter = LaneCounter(lanes=_sample_lanes())
    result = DetectionResult(
        detections=[
            _make_detection("motorcycle", (80, 80)),    # 0.5
            _make_detection("motorcycle", (100, 80)),   # 0.5
            _make_detection("car", (120, 80)),          # 1.0 -> North = 2.0 (Low)
            _make_detection("bus", (280, 80)),          # 2.5
            _make_detection("truck", (320, 80)),        # 3.0
            _make_detection("truck", (340, 100)),       # 3.0 -> East = 8.5 (Moderate)
        ],
        counts_by_class={"car": 1, "motorcycle": 2, "bus": 1, "truck": 2},
        total_count=6,
    )

    stats, _ = counter.assign_detections(result, frame_shape=(300, 400, 3))
    densities = estimator.estimate_all(stats)
    busiest = estimator.get_busiest_lane(densities)

    assert densities["North"].pcu_score == 2.0
    assert densities["North"].density_level == "Low"
    assert densities["East"].pcu_score == 8.5
    assert densities["East"].density_level == "Moderate"
    assert busiest is not None
    assert busiest.lane_name == "East"

    assert estimator.classify_density(18.0) == "High"
    assert estimator.classify_density(30.0) == "Severe"


def test_traffic_analyzer_end_to_end_and_video_output(tmp_path: Path) -> None:
    """TrafficAnalyzer should integrate detector + lane counter + density and save video."""
    input_video = tmp_path / "stage3_test.mp4"
    output_video = tmp_path / "stage3_out.mp4"

    writer = cv2.VideoWriter(
        str(input_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (400, 300),
    )
    for _ in range(4):
        writer.write(np.zeros((300, 400, 3), dtype=np.uint8))
    writer.release()

    mock_detector = MagicMock()
    mock_detector.detect.return_value = DetectionResult(
        detections=[
            _make_detection("car", (100, 100)),
            _make_detection("truck", (300, 100)),
        ],
        counts_by_class={"car": 1, "motorcycle": 0, "bus": 0, "truck": 1},
        total_count=2,
    )
    mock_detector.annotate_frame.side_effect = lambda frame, res, show_hud=False: frame.copy()

    analyzer = TrafficAnalyzer(
        detector=mock_detector,
        lane_counter=LaneCounter(lanes=_sample_lanes()),
        density_estimator=DensityEstimator(),
    )

    summary = analyze_video(
        video_path=input_video,
        analyzer=analyzer,
        resize_width=400,
        frame_skip=2,
        display=False,
        output_path=output_video,
    )

    assert summary["frames_read"] == 4
    assert summary["frames_processed"] == 2
    assert summary["avg_count_by_lane"] == {"North": 1.0, "East": 1.0}
    assert summary["avg_pcu_by_lane"] == {"North": 1.0, "East": 3.0}
    assert output_video.exists()
    assert output_video.stat().st_size > 0
