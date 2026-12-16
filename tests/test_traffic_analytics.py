"""Tests for dashboard analytics, data provenance, and report records."""

from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from src.congestion_predictor import CongestionPredictor
from src.density_estimator import DensityEstimator, LaneDensity
from src.detector import DetectionResult
from src.emergency_detection import EmergencySignal
from src.signal_controller import SignalController
from src.traffic_analytics import (
    build_junction_summary_rows,
    calculate_forecast_metrics,
    count_matched_traffic_samples,
    estimate_lane_red_delay,
    observation_status,
    records_to_csv_bytes,
    summarize_matched_traffic_samples,
)
from src.traffic_analyzer import TrafficAnalyzer
from src.utils import load_config


def test_missing_and_stale_junction_data_remain_unavailable() -> None:
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    rows = build_junction_summary_rows(
        ["JUNCTION-1", "JUNCTION-2"],
        {
            "JUNCTION-1": {
                "observed_at": now - timedelta(seconds=11),
                "vehicle_count": 99,
                "lane_metrics": [
                    {"Lane": "North", "Vehicles": 99, "PCU": 20.0, "Density": "High"}
                ],
            }
        },
        now,
        stale_after_seconds=10,
    )

    assert rows[0]["Data status"] == "STALE"
    assert rows[0]["Vehicles in sample"] is None
    assert rows[0]["Total PCU"] is None
    assert rows[1]["Data status"] == "UNAVAILABLE"
    assert rows[1]["Vehicles in sample"] is None
    assert observation_status(None, now, 10) == "UNAVAILABLE"


def test_fresh_junction_summary_uses_sample_counts_and_lane_pcu() -> None:
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    rows = build_junction_summary_rows(
        ["JUNCTION-1"],
        {
            "JUNCTION-1": {
                "observed_at": now,
                "vehicle_count": 7,
                "lane_metrics": [
                    {"Lane": "North", "Vehicles": 3, "PCU": 3.0, "Density": "Low"},
                    {"Lane": "East", "Vehicles": 4, "PCU": 16.0, "Density": "High"},
                ],
                "signal": {"phase": "GREEN", "active_lane": "East", "mode": "adaptive"},
            }
        },
        now,
        stale_after_seconds=10,
    )

    assert rows[0]["Data status"] == "AVAILABLE"
    assert rows[0]["Vehicles in sample"] == 7
    assert rows[0]["Total PCU"] == 19.0
    assert rows[0]["Worst lane congestion"] == "High"
    assert rows[0]["Active signal"] == "GREEN — East"


def test_red_delay_is_an_estimate_and_requires_a_complete_interval() -> None:
    records = [
        {
            "junction_id": "JUNCTION-1",
            "run_id": "run-a",
            "Green Lane": "North",
            "mode": "adaptive",
            "simulation_elapsed_seconds": 0.0,
            "duration_seconds": 10.0,
        },
        {
            "junction_id": "JUNCTION-1",
            "run_id": "run-a",
            "Green Lane": "North",
            "mode": "adaptive",
            "simulation_elapsed_seconds": 40.0,
            "duration_seconds": 10.0,
        },
        {
            "junction_id": "JUNCTION-1",
            "run_id": "run-b",
            "lane_name": "East",
            "mode": "fixed",
            "simulation_elapsed_seconds": 0.0,
            "duration_seconds": 30.0,
        },
    ]

    estimates = estimate_lane_red_delay(records)

    assert len(estimates) == 1
    assert estimates[0]["Estimate status"] == "ESTIMATED"
    assert estimates[0]["Mean red-delay estimate (s)"] == 11.25
    assert estimates[0]["Completed intervals"] == 1
    assert estimates[0]["Lane"] == "North"


def test_forecast_metrics_require_five_paired_observations() -> None:
    four_pairs = [
        {"predicted_pcu": float(i), "actual_pcu": float(i + 1)}
        for i in range(4)
    ]
    five_pairs = four_pairs + [{"predicted_pcu": 4.0, "actual_pcu": 5.0}]

    unavailable = calculate_forecast_metrics(four_pairs)
    available = calculate_forecast_metrics(five_pairs)
    with_pending = calculate_forecast_metrics(
        five_pairs + [{"predicted_pcu": 99.0, "actual_pcu": None}]
    )

    assert unavailable["mae_pcu"] is None
    assert unavailable["paired_observations"] == 4
    assert available["mae_pcu"] == 1.0
    assert available["rmse_pcu"] == 1.0
    assert with_pending["paired_observations"] == 5


def test_matched_mode_samples_require_same_junction_clip_frame_and_lane() -> None:
    records = [
        {
            "junction_id": "JUNCTION-1",
            "source_key": "/clips/a.mp4",
            "frame_index": 10,
            "lane_name": "North",
            "mode": "fixed",
        },
        {
            "junction_id": "JUNCTION-1",
            "source_key": "/clips/a.mp4",
            "frame_index": 10,
            "lane_name": "North",
            "mode": "adaptive",
        },
        {
            "junction_id": "JUNCTION-2",
            "source_key": "/clips/a.mp4",
            "frame_index": 10,
            "lane_name": "North",
            "mode": "adaptive",
        },
    ]

    assert count_matched_traffic_samples(records) == 1


def test_matched_mode_summary_uses_only_common_traffic_samples() -> None:
    records = [
        {
            "junction_id": "JUNCTION-1",
            "source_key": "/clips/a.mp4",
            "frame_index": 10,
            "lane_name": "North",
            "mode": "fixed",
            "pcu": 3.0,
        },
        {
            "junction_id": "JUNCTION-1",
            "source_key": "/clips/a.mp4",
            "frame_index": 10,
            "lane_name": "North",
            "mode": "adaptive",
            "pcu": 4.0,
        },
        {
            "junction_id": "JUNCTION-2",
            "source_key": "/clips/a.mp4",
            "frame_index": 10,
            "lane_name": "North",
            "mode": "adaptive",
            "pcu": 99.0,
        },
    ]

    summary = summarize_matched_traffic_samples(records)

    assert summary == [
        {
            "Mode": "FIXED",
            "Matched samples": 1,
            "PCU samples represented": 1,
            "Mean calculated PCU on matched samples": 3.0,
        },
        {
            "Mode": "ADAPTIVE",
            "Matched samples": 1,
            "PCU samples represented": 1,
            "Mean calculated PCU on matched samples": 4.0,
        },
    ]


def test_csv_report_generation_keeps_headers_for_empty_reports() -> None:
    content = records_to_csv_bytes(
        [{"junction_id": "JUNCTION-1", "pcu": 3.5}],
        ["junction_id", "pcu"],
    )
    empty_content = records_to_csv_bytes([], ["junction_id", "pcu"])

    result = pd.read_csv(BytesIO(content))
    empty_result = pd.read_csv(BytesIO(empty_content))
    assert result.to_dict("records") == [{"junction_id": "JUNCTION-1", "pcu": 3.5}]
    assert list(empty_result.columns) == ["junction_id", "pcu"]


def test_dashboard_renders_analytics_without_observations() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app_test = AppTest.from_file(app_path, default_timeout=60)

    app_test.run()

    assert not app_test.exception
    assert len(app_test.metric) == 4
    assert "Unavailable" in app_test.metric[0].value
    assert any(
        "Fixed vs Adaptive Performance Experiment" in heading.value
        for heading in app_test.header
    )
    assert any("Start comparison" in button.label for button in app_test.button)


@pytest.mark.parametrize("junction_id", ["JUNCTION-1", "JUNCTION-2", "JUNCTION-3"])
def test_dashboard_records_use_the_selected_junction_id(
    monkeypatch: pytest.MonkeyPatch,
    junction_id: str,
    tmp_path: Path,
) -> None:
    cfg = load_config("config/settings.yaml")
    cfg["junctions"][junction_id]["emergency"]["enabled"] = True
    cfg["junctions"][junction_id]["prediction"]["database_path"] = str(
        tmp_path / "junction_history.sqlite3"
    )
    detector = MagicMock()
    detector.detect.return_value = DetectionResult(
        detections=[],
        counts_by_class={"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
        total_count=0,
    )
    monkeypatch.setattr(app, "get_cached_detector", lambda **_: detector)

    analyzer = app._build_analyzer_from_sidebar(
        cfg=cfg,
        confidence=0.35,
        imgsz=640,
        signal_mode="adaptive",
        min_green=10,
        max_green=60,
        seconds_per_pcu=1.8,
        emergency_cfg=cfg["emergency"],
        junction_id=junction_id,
    )
    now = datetime.now(timezone.utc)
    lane_name = "Lane 1 (North)"
    analysis = analyzer.analyze_frame(
        np.zeros((100, 100, 3), dtype=np.uint8),
        emergency_input=EmergencySignal(
            active=True,
            lane_name=lane_name,
            timestamp=now,
        ),
        observed_at=now,
    )

    assert analyzer.junction_id == junction_id
    assert analyzer.signal_controller.junction_id == junction_id
    assert analyzer.congestion_predictor is not None
    assert analyzer.congestion_predictor.junction_id == junction_id
    assert analysis.lane_forecasts[lane_name].junction_id == junction_id
    assert analysis.junction_id == junction_id
    assert analyzer.congestion_predictor.history_for_lane(lane_name)[0].junction_id == junction_id
    assert analysis.emergency_events
    assert {event.junction_id for event in analysis.emergency_events} == {junction_id}
    summary = build_junction_summary_rows(
        [junction_id],
        {
            junction_id: {
                "observed_at": now,
                "vehicle_count": analysis.detection_result.total_count,
                "lane_metrics": [
                    {
                        "Lane": name,
                        "Vehicles": density.vehicle_count,
                        "PCU": density.pcu_score,
                        "Density": density.density_level,
                    }
                    for name, density in analysis.lane_densities.items()
                ],
            }
        },
        now,
        stale_after_seconds=300,
    )
    assert summary[0]["Junction"] == junction_id


def test_prediction_history_includes_forecasts_awaiting_observation() -> None:
    predictor = CongestionPredictor(
        density_estimator=DensityEstimator(),
        junction_id="JUNCTION-3",
        forecast_horizon_seconds=30,
        minimum_observations=2,
        prediction_interval_seconds=1,
    )
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)

    try:
        for seconds, pcu in ((0, 1.0), (10, 2.0)):
            predictor.observe_and_predict(
                {
                    "North": LaneDensity(
                        lane_name="North",
                        vehicle_count=1,
                        counts_by_class={"car": 1},
                        pcu_score=pcu,
                        density_level="Low",
                    )
                },
                origin + timedelta(seconds=seconds),
            )
        history = predictor.prediction_history()
    finally:
        predictor.close()

    assert len(history) == 1
    assert history[0]["junction_id"] == "JUNCTION-3"
    assert history[0]["actual_at"] is None
    assert history[0]["observation_status"] == "awaiting_observation"


def test_analyzer_rejects_mismatched_component_junction_ids() -> None:
    predictor = CongestionPredictor(
        density_estimator=DensityEstimator(),
        junction_id="JUNCTION-2",
    )
    try:
        with pytest.raises(ValueError, match="junction IDs must match"):
            TrafficAnalyzer(
                detector=MagicMock(),
                lane_counter=MagicMock(),
                density_estimator=DensityEstimator(),
                signal_controller=SignalController(
                    lane_names=["North"],
                    junction_id="JUNCTION-1",
                ),
                congestion_predictor=predictor,
                junction_id="JUNCTION-1",
            )
    finally:
        predictor.close()


def test_file_backed_prediction_history_survives_runs_and_stays_junction_scoped(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "prediction_history.sqlite3"
    density_estimator = DensityEstimator()
    first_run = CongestionPredictor(
        density_estimator=density_estimator,
        junction_id="JUNCTION-1",
        forecast_horizon_seconds=30,
        minimum_observations=2,
        prediction_interval_seconds=1,
        database_path=database_path,
    )
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)

    try:
        for seconds, pcu in ((0, 1.0), (10, 2.0), (40, 4.0)):
            first_run.observe_and_predict(
                {
                    "North": LaneDensity(
                        lane_name="North",
                        vehicle_count=int(pcu),
                        counts_by_class={"car": int(pcu)},
                        pcu_score=pcu,
                        density_level="Low",
                    )
                },
                origin + timedelta(seconds=seconds),
            )
        first_run_history = first_run.prediction_history()
    finally:
        first_run.close()

    reloaded_history = CongestionPredictor.load_prediction_history(
        database_path,
        "JUNCTION-1",
    )
    other_junction_history = CongestionPredictor.load_prediction_history(
        database_path,
        "JUNCTION-2",
    )

    assert reloaded_history == first_run_history
    assert any(record["actual_at"] is not None for record in reloaded_history)
    assert all(record["junction_id"] == "JUNCTION-1" for record in reloaded_history)
    assert other_junction_history == []
    assert CongestionPredictor.load_prediction_history(":memory:", "JUNCTION-1") == []
