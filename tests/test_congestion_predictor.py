"""Tests for timestamp-based congestion forecasting and evaluation storage."""

from datetime import datetime, timedelta, timezone

from src.congestion_predictor import (
    CongestionPredictor,
    LinearTrendForecaster,
    TrafficObservation,
)
from src.density_estimator import DensityEstimator, LaneDensity


def _density(lane_name: str, pcu: float) -> LaneDensity:
    estimator = DensityEstimator()
    return LaneDensity(
        lane_name=lane_name,
        vehicle_count=int(round(pcu)),
        counts_by_class={},
        pcu_score=pcu,
        density_level=estimator.classify_density(pcu),
    )


def test_linear_forecaster_uses_elapsed_seconds_not_observation_counts() -> None:
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    target = origin + timedelta(seconds=30)
    forecaster = LinearTrendForecaster()

    prediction = forecaster.predict(
        [
            (origin, 1.0),
            (origin + timedelta(seconds=10), 2.0),
            (origin + timedelta(seconds=20), 3.0),
        ],
        target,
    )

    assert prediction == 4.0


def test_median_smoothing_reduces_a_single_spike() -> None:
    predictor = CongestionPredictor(
        density_estimator=DensityEstimator(),
        minimum_observations=3,
        smoothing_window_observations=3,
    )
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    observations = [
        TrafficObservation(
            junction_id="JUNCTION-1",
            lane_name="North",
            observed_at=origin,
            vehicle_count=1,
            pcu_value=1.0,
        ),
        TrafficObservation(
            junction_id="JUNCTION-1",
            lane_name="North",
            observed_at=origin + timedelta(seconds=10),
            vehicle_count=100,
            pcu_value=100.0,
        ),
        TrafficObservation(
            junction_id="JUNCTION-1",
            lane_name="North",
            observed_at=origin + timedelta(seconds=20),
            vehicle_count=2,
            pcu_value=2.0,
        ),
    ]

    smoothed = predictor._smooth(observations)

    assert smoothed[-1][1] == 2.0
    assert smoothed[-1][1] < smoothed[-2][1]


def test_prediction_targets_exact_horizon_and_stores_observed_comparison() -> None:
    predictor = CongestionPredictor(
        density_estimator=DensityEstimator(),
        forecast_horizon_seconds=30.0,
        minimum_observations=3,
        smoothing_window_observations=3,
        prediction_interval_seconds=1.0,
    )
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for seconds, pcu in ((0, 1.0), (10, 2.0), (20, 3.0)):
        forecasts, evaluations = predictor.observe_and_predict(
            {"North": _density("North", pcu)},
            origin + timedelta(seconds=seconds),
        )

    forecast = forecasts["North"]
    assert forecast.status == "estimated"
    assert forecast.target_at == origin + timedelta(seconds=50)
    assert forecast.target_at - forecast.issued_at == timedelta(seconds=30)

    forecasts, evaluations = predictor.observe_and_predict(
        {"North": _density("North", 4.0)},
        origin + timedelta(seconds=50),
    )

    assert evaluations
    record = predictor.recent_evaluations(limit=10)[0]
    assert record["actual_pcu"] == 4.0
    assert record["actual_elapsed_seconds"] == 30.0
    assert record["horizon_seconds"] == 30.0
    assert record["predicted_pcu"] is not None
