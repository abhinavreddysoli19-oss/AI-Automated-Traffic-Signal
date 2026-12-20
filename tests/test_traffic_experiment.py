"""Tests for controlled fixed-time versus adaptive signal experiments."""

from datetime import datetime, timezone
import csv
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

import src.traffic_experiment as experiment
from src.density_estimator import DensityEstimator, LaneDensity
from src.detector import Detection, DetectionResult
from src.lane_counter import LaneCounter
from src.signal_controller import SignalController
from src.traffic_analyzer import TrafficAnalyzer, stream_video_analysis
from src.traffic_experiment import (
    TrafficObservation,
    experiment_to_csv_bytes,
    percentage_difference,
    signed_percentage_change,
    run_fixed_adaptive_experiment,
)


LANES = ["North", "East"]
JUNCTION_ID = "JUNCTION-1"
VIDEO_ID = "sha256:video-a"
OBSERVED_AT = datetime(2026, 12, 16, tzinfo=timezone.utc)


def _density(lane: str, vehicles: int, pcu: float) -> LaneDensity:
    return LaneDensity(
        lane_name=lane,
        vehicle_count=vehicles,
        counts_by_class={"car": vehicles},
        pcu_score=pcu,
        density_level="Low",
    )


def _observation(
    frame_index: int,
    *,
    densities: dict[str, LaneDensity] | None = None,
    elapsed: float = 0.1,
    detected: int | None = 2,
    junction_id: str = JUNCTION_ID,
    video_identifier: str = VIDEO_ID,
) -> TrafficObservation:
    return TrafficObservation(
        junction_id=junction_id,
        video_identifier=video_identifier,
        frame_index=frame_index,
        video_timestamp_seconds=(frame_index - 1) / 25,
        elapsed_seconds=elapsed,
        observed_at=OBSERVED_AT,
        detected_vehicle_count=detected,
        lane_densities=densities,
    )


def _settings(**overrides: object) -> dict[str, object]:
    return {
        "min_green_seconds": 4,
        "max_green_seconds": 30,
        "base_green_seconds": 3,
        "seconds_per_pcu": 2,
        "yellow_seconds": 1,
        "all_red_seconds": 1,
        "fixed_timer_seconds": 10,
        **overrides,
    }


def _run(observations: list[TrafficObservation], **overrides: object) -> dict[str, object]:
    return run_fixed_adaptive_experiment(
        observations,
        junction_id=JUNCTION_ID,
        video_identifier=VIDEO_ID,
        video_name="traffic.mp4",
        lane_names=LANES,
        signal_settings=_settings(),
        experiment_id="experiment-test",
        **overrides,
    )


def test_controllers_receive_the_same_observation_and_have_independent_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[SignalController] = []
    real_controller = SignalController

    class ObservedController(real_controller):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.received: list[tuple[int, dict[str, float]]] = []
            self.initial_received: tuple[int, str] | None = None
            created.append(self)

        def initialize_from_densities(
            self,
            lane_densities: dict[str, LaneDensity],
            coordination_context: dict[str, object] | None = None,
            initial_lane: str | None = None,
        ):
            self.initial_received = (id(lane_densities), initial_lane or "")
            return super().initialize_from_densities(
                lane_densities,
                coordination_context=coordination_context,
                initial_lane=initial_lane,
            )

        def step(self, elapsed_seconds: float, lane_densities: dict[str, LaneDensity], **kwargs: object):
            self.received.append(
                (
                    id(lane_densities),
                    {lane: density.pcu_score for lane, density in lane_densities.items()},
                )
            )
            return super().step(elapsed_seconds, lane_densities, **kwargs)

    monkeypatch.setattr(experiment, "SignalController", ObservedController)
    samples = [
        _observation(
            1,
            densities={"North": _density("North", 1, 1.0), "East": _density("East", 2, 2.0)},
        ),
        _observation(
            2,
            densities={"North": _density("North", 3, 3.0), "East": _density("East", 1, 1.0)},
        ),
    ]

    _run(samples)

    fixed, adaptive = created
    assert fixed is not adaptive
    assert fixed.initial_received == adaptive.initial_received
    assert fixed.initial_received[1] == "North"
    assert fixed.received == adaptive.received
    assert [sample[0] for sample in fixed.received] == [
        sample[0] for sample in adaptive.received
    ]
    assert fixed.skipped_cycles is not adaptive.skipped_cycles
    fixed.skipped_cycles["North"] = 99
    assert adaptive.skipped_cycles["North"] != 99
    assert fixed.active_lane == adaptive.active_lane
    assert fixed.assigned_green_seconds != adaptive.assigned_green_seconds


def test_fixed_and_adaptive_green_allocations_use_configured_timings() -> None:
    result = _run(
        [
            _observation(
                1,
                densities={
                    "North": _density("North", 1, 1.0),
                    "East": _density("East", 2, 2.0),
                },
                elapsed=7.0,
            )
        ]
    )

    fixed = result["mode_results"]["fixed"]
    adaptive = result["mode_results"]["adaptive"]
    assert fixed["total_green_seconds_by_lane"] == {"North": 10.0, "East": 0.0}
    assert adaptive["total_green_seconds_by_lane"] == {"North": 5.0, "East": 7.0}
    assert adaptive["average_green_seconds_by_lane"] == {"North": 5.0, "East": 7.0}
    assert result["lane_results"][0]["More green allocated"] == "Fixed"
    assert result["lane_results"][1]["More green allocated"] == "Adaptive"


def test_signed_percentage_change_is_directional_and_handles_zero_baseline() -> None:
    assert signed_percentage_change(20, 15) == -25.0
    assert signed_percentage_change(20, 25) == 25.0
    assert signed_percentage_change(0, 5) is None
    assert signed_percentage_change(None, 5) is None


def test_percentage_difference_uses_fixed_baseline_and_handles_zero() -> None:
    assert percentage_difference(20, 15) == 25.0
    assert percentage_difference(0, 0) is None
    assert percentage_difference(0, 5) is None
    assert percentage_difference(None, 5) is None


def test_experiment_reports_mode_closer_to_observed_pcu_shares() -> None:
    result = _run(
        [
            _observation(
                1,
                densities={
                    "North": _density("North", 1, 1.0),
                    "East": _density("East", 9, 9.0),
                },
                elapsed=20.0,
            )
        ]
    )

    assert result["demand_closer_mode"] == "adaptive"
    assert result["mode_results"]["adaptive"][
        "demand_alignment_mean_absolute_share_error"
    ] < result["mode_results"]["fixed"]["demand_alignment_mean_absolute_share_error"]
    assert "Adaptive allocation had the lower" in result["interpretation"]


def test_incomplete_signal_cycles_are_not_used_for_cycle_or_delay_averages() -> None:
    result = _run(
        [
            _observation(
                1,
                densities={"North": _density("North", 1, 1.0)},
            )
        ]
    )

    for mode in ("fixed", "adaptive"):
        metrics = result["mode_results"][mode]
        assert metrics["completed_signal_cycles"] == 0
        assert metrics["average_signal_cycle_duration_seconds"] is None
        assert metrics["estimated_red_delay_seconds"] is None


def test_complete_signal_cycles_use_same_lane_green_starts_for_averages() -> None:
    result = _run(
        [
            _observation(
                1,
                densities={
                    "North": _density("North", 1, 1.0),
                    "East": _density("East", 2, 2.0),
                },
                elapsed=24.0,
            )
        ]
    )

    fixed = result["mode_results"]["fixed"]
    adaptive = result["mode_results"]["adaptive"]
    assert fixed["completed_signal_cycles"] == 1
    assert fixed["average_signal_cycle_duration_seconds"] == 24.0
    assert fixed["estimated_red_delay_seconds"] == 4.08
    assert adaptive["completed_signal_cycles"] == 2
    assert adaptive["average_signal_cycle_duration_seconds"] == 16.0
    assert adaptive["estimated_red_delay_seconds"] == 3.15


def test_missing_observations_remain_unavailable_in_lane_results() -> None:
    result = _run(
        [
            _observation(1, densities=None, detected=None),
            _observation(
                2,
                densities={"North": _density("North", 2, 2.0)},
                detected=2,
            ),
        ]
    )

    fixed = result["mode_results"]["fixed"]
    assert fixed["total_detected_vehicles"] is None
    assert fixed["total_pcu"] is None
    assert fixed["lane_vehicle_counts"] == {"North": None, "East": None}
    assert fixed["lane_pcu_demand"] == {"North": None, "East": None}
    assert fixed["detected_vehicle_observation_samples"] == 1
    assert fixed["lane_observation_samples_by_lane"] == {"North": 1, "East": 0}
    assert result["lane_results"][0]["Lane data status"] == "INCOMPLETE"
    assert result["lane_results"][1]["Lane data status"] == "UNAVAILABLE"
    assert result["lane_results"][1]["Observed PCU demand"] is None
    assert result["lane_results"][1]["Adaptive assigned green (s)"] is not None


def test_empty_stream_marks_experiment_metrics_unavailable() -> None:
    result = _run([])

    assert result["status"] == "NO DATA"
    assert result["frame_count"] == 0
    assert result["mode_results"]["fixed"]["total_detected_vehicles"] is None
    assert result["mode_results"]["adaptive"]["total_pcu"] is None
    assert result["mode_results"]["fixed"]["completed_signal_cycles"] is None
    assert all(row["Absolute difference"] is None for row in result["comparisons"])


def test_rerunning_experiment_starts_with_fresh_controller_records() -> None:
    sample = [_observation(1, elapsed=0.0)]

    first = _run(sample)
    second = _run(sample)

    assert first["green_start_records"] == second["green_start_records"]
    assert len(second["green_start_records"]) == 2
    assert second["frame_count"] == 1


def test_video_detections_are_created_once_then_shared_with_both_modes(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    detector = MagicMock()
    detector.detect.return_value = DetectionResult(
        detections=[
            Detection(2, "car", 0.9, (8, 5, 24, 20), (16, 20)),
            Detection(7, "truck", 0.9, (40, 5, 56, 20), (48, 20)),
        ],
        counts_by_class={"car": 1, "truck": 1},
        total_count=2,
    )
    detector.annotate_frame.side_effect = lambda frame, _result, show_hud=False: frame.copy()
    analyzer = TrafficAnalyzer(
        detector=detector,
        lane_counter=LaneCounter(
            lanes={
                "North": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
                "East": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]],
            }
        ),
        density_estimator=DensityEstimator(),
        junction_id=JUNCTION_ID,
    )

    def observations():
        for event in stream_video_analysis(
            video_path,
            analyzer,
            resize_width=64,
            frame_skip=1,
            signal_time_scale=0.5,
        ):
            yield TrafficObservation(
                junction_id=JUNCTION_ID,
                video_identifier=VIDEO_ID,
                frame_index=event.frame_index,
                video_timestamp_seconds=(event.frame_index - 1) / event.fps,
                elapsed_seconds=event.elapsed_seconds,
                observed_at=event.observed_at or OBSERVED_AT,
                detected_vehicle_count=event.analysis.detection_result.total_count,
                lane_densities=event.analysis.lane_densities,
            )

    result = run_fixed_adaptive_experiment(
        observations(),
        junction_id=JUNCTION_ID,
        video_identifier=VIDEO_ID,
        video_name="synthetic.mp4",
        lane_names=LANES,
        signal_settings=_settings(),
    )

    assert result["frame_count"] == 3
    assert detector.detect.call_count == 3
    for mode in ("fixed", "adaptive"):
        assert result["mode_results"][mode]["total_detected_vehicles"] == 6
        assert result["mode_results"][mode]["total_pcu"] == 12.0
        assert result["mode_results"][mode]["lane_vehicle_counts"] == {
            "North": 3,
            "East": 3,
        }
        assert result["mode_results"][mode]["lane_pcu_demand"] == {
            "North": 3.0,
            "East": 9.0,
        }


@pytest.mark.parametrize(
    ("junction_id", "video_identifier", "message"),
    [
        ("JUNCTION-2", VIDEO_ID, "different junction"),
        (JUNCTION_ID, "sha256:video-b", "different video"),
    ],
)
def test_mismatched_junction_or_video_is_rejected(
    junction_id: str,
    video_identifier: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _run(
            [
                _observation(
                    1,
                    junction_id=junction_id,
                    video_identifier=video_identifier,
                )
            ]
        )


def test_duplicate_frame_samples_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        _run([_observation(1), _observation(1)])


def test_experiment_csv_contains_configuration_metrics_and_lane_results() -> None:
    result = _run(
        [
            _observation(
                1,
                densities={"North": _density("North", 1, 1.0)},
            )
        ]
    )

    rows = list(
        csv.DictReader(
            StringIO(experiment_to_csv_bytes(result).decode("utf-8"))
        )
    )
    assert rows[0]["record_type"] == "configuration"
    assert rows[0]["experiment_id"] == "experiment-test"
    assert rows[0]["junction_id"] == JUNCTION_ID
    assert rows[0]["video_identifier"] == VIDEO_ID
    assert "fixed_timer_seconds" in rows[0]["signal_settings_json"]
    assert any(row["record_type"] == "metric" for row in rows)
    north = next(row for row in rows if row["record_type"] == "lane" and row["lane"] == "North")
    assert north["observed_vehicle_count"] == "1"
    assert north["observed_pcu_demand"] == "1.0"
    assert north["fixed_value"] == "10.0"
    assert north["adaptive_value"] == "5.0"
