"""Time-windowed lane history and baseline congestion forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import sqlite3
from statistics import median
from typing import Protocol, Sequence
from uuid import uuid4

from src.density_estimator import DensityEstimator, LaneDensity


@dataclass(frozen=True)
class TrafficObservation:
    """Validated lane traffic measured at a specific instant."""

    junction_id: str
    lane_name: str
    observed_at: datetime
    vehicle_count: int
    pcu_value: float

    def __post_init__(self) -> None:
        if not isinstance(self.junction_id, str) or not self.junction_id.strip():
            raise ValueError("Observation junction_id must be a non-empty string.")
        if not isinstance(self.lane_name, str) or not self.lane_name.strip():
            raise ValueError("Observation lane_name must be a non-empty string.")
        if (
            not isinstance(self.observed_at, datetime)
            or self.observed_at.tzinfo is None
            or self.observed_at.utcoffset() is None
        ):
            raise ValueError("Observation timestamp must be timezone-aware.")
        if type(self.vehicle_count) is not int or self.vehicle_count < 0:
            raise ValueError("Observation vehicle_count must be a non-negative integer.")
        if isinstance(self.pcu_value, bool) or not math.isfinite(float(self.pcu_value)):
            raise ValueError("Observation pcu_value must be finite and non-negative.")
        if self.pcu_value < 0:
            raise ValueError("Observation pcu_value must be finite and non-negative.")

        object.__setattr__(self, "junction_id", self.junction_id.strip())
        object.__setattr__(self, "lane_name", self.lane_name.strip())
        object.__setattr__(self, "observed_at", self.observed_at.astimezone(timezone.utc))
        object.__setattr__(self, "pcu_value", float(self.pcu_value))


@dataclass(frozen=True)
class LaneForecast:
    """Forecast estimate for one lane, or an explicit insufficient-data result."""

    junction_id: str
    lane_name: str
    issued_at: datetime
    target_at: datetime
    horizon_seconds: float
    predicted_pcu: float | None
    predicted_density_level: str | None
    status: str
    observations_used: int
    method: str
    smoothed_current_pcu: float | None


@dataclass(frozen=True)
class ForecastEvaluation:
    """A stored prediction paired with its first subsequent observation at/after target."""

    prediction_id: str
    junction_id: str
    lane_name: str
    issued_at: datetime
    target_at: datetime
    actual_at: datetime
    horizon_seconds: float
    actual_elapsed_seconds: float
    predicted_pcu: float
    predicted_density_level: str
    actual_pcu: float
    actual_density_level: str
    method: str

    def to_record(self) -> dict[str, str | float]:
        """Return a dashboard/CSV-friendly comparison without claiming accuracy."""
        return {
            "prediction_id": self.prediction_id,
            "junction_id": self.junction_id,
            "lane_name": self.lane_name,
            "issued_at": self.issued_at.isoformat(),
            "target_at": self.target_at.isoformat(),
            "actual_at": self.actual_at.isoformat(),
            "horizon_seconds": self.horizon_seconds,
            "actual_elapsed_seconds": self.actual_elapsed_seconds,
            "predicted_pcu": self.predicted_pcu,
            "predicted_density_level": self.predicted_density_level,
            "actual_pcu": self.actual_pcu,
            "actual_density_level": self.actual_density_level,
            "method": self.method,
        }


class CongestionForecaster(Protocol):
    """Pluggable forecast algorithm interface."""

    @property
    def method_name(self) -> str:
        """Stable method identifier stored with each prediction."""
        ...

    def predict(
        self,
        observations: Sequence[tuple[datetime, float]],
        target_at: datetime,
    ) -> float:
        """Estimate PCU at target_at from timestamped, smoothed lane observations."""
        ...


class LinearTrendForecaster:
    """Fit a simple least-squares trend to smoothed PCU observations."""

    @property
    def method_name(self) -> str:
        return "smoothed_linear_trend"

    def predict(
        self,
        observations: Sequence[tuple[datetime, float]],
        target_at: datetime,
    ) -> float:
        if len(observations) < 2:
            raise ValueError("Linear trend forecasting requires at least two observations.")

        origin = observations[0][0]
        x_values = [(timestamp - origin).total_seconds() for timestamp, _ in observations]
        y_values = [value for _, value in observations]
        target_x = (target_at - origin).total_seconds()
        mean_x = sum(x_values) / len(x_values)
        mean_y = sum(y_values) / len(y_values)
        variance_x = sum((x - mean_x) ** 2 for x in x_values)
        if variance_x <= 0.0:
            raise ValueError("Forecast observation timestamps must have elapsed time.")

        covariance = sum(
            (x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values)
        )
        slope = covariance / variance_x
        prediction = mean_y + slope * (target_x - mean_x)
        return round(max(0.0, prediction), 2)


class CongestionPredictor:
    """Collect per-junction traffic history, forecast lanes, and retain evaluations."""

    def __init__(
        self,
        density_estimator: DensityEstimator,
        junction_id: str = "JUNCTION-1",
        history_window_seconds: float = 1800.0,
        forecast_horizon_seconds: float = 300.0,
        minimum_observations: int = 3,
        smoothing_window_observations: int = 3,
        prediction_interval_seconds: float = 30.0,
        database_path: str | Path = ":memory:",
        forecaster: CongestionForecaster | None = None,
    ) -> None:
        numeric_settings = (
            float(history_window_seconds),
            float(forecast_horizon_seconds),
            float(prediction_interval_seconds),
        )
        if not all(math.isfinite(value) and value > 0.0 for value in numeric_settings):
            raise ValueError("Prediction window, horizon, and interval must be finite and positive.")
        if type(minimum_observations) is not int or minimum_observations < 2:
            raise ValueError("minimum_observations must be an integer of at least two.")
        if (
            type(smoothing_window_observations) is not int
            or smoothing_window_observations < 1
        ):
            raise ValueError("smoothing_window_observations must be a positive integer.")
        if not isinstance(junction_id, str) or not junction_id.strip():
            raise ValueError("junction_id must be a non-empty string.")

        self.density_estimator = density_estimator
        self.junction_id = junction_id.strip()
        self.history_window_seconds = numeric_settings[0]
        self.forecast_horizon_seconds = numeric_settings[1]
        self.minimum_observations = minimum_observations
        self.smoothing_window_observations = smoothing_window_observations
        self.prediction_interval_seconds = numeric_settings[2]
        self.forecaster = forecaster or LinearTrendForecaster()

        database = str(database_path)
        if database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database, timeout=30.0)
        self._connection.row_factory = sqlite3.Row
        self._initialize_database()

    def _initialize_database(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS traffic_observations (
                junction_id TEXT NOT NULL,
                lane_name TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                vehicle_count INTEGER NOT NULL,
                pcu_value REAL NOT NULL,
                PRIMARY KEY (junction_id, lane_name, observed_at)
            );
            CREATE INDEX IF NOT EXISTS traffic_observations_time
                ON traffic_observations (junction_id, lane_name, observed_at);
            CREATE TABLE IF NOT EXISTS congestion_predictions (
                prediction_id TEXT PRIMARY KEY,
                junction_id TEXT NOT NULL,
                lane_name TEXT NOT NULL,
                issued_at TEXT NOT NULL,
                target_at TEXT NOT NULL,
                horizon_seconds REAL NOT NULL,
                predicted_pcu REAL NOT NULL,
                predicted_density_level TEXT NOT NULL,
                method TEXT NOT NULL,
                observations_used INTEGER NOT NULL,
                actual_at TEXT,
                actual_elapsed_seconds REAL,
                actual_pcu REAL,
                actual_density_level TEXT
            );
            CREATE INDEX IF NOT EXISTS congestion_predictions_pending
                ON congestion_predictions (junction_id, lane_name, actual_at, target_at);
            """
        )
        self._connection.commit()

    @staticmethod
    def _utc_iso(timestamp: datetime) -> str:
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Prediction timestamps must be timezone-aware.")
        return timestamp.astimezone(timezone.utc).isoformat()

    def _history_for(
        self, lane_name: str, as_of: datetime
    ) -> list[TrafficObservation]:
        cutoff = as_of - timedelta(seconds=self.history_window_seconds)
        rows = self._connection.execute(
            """
            SELECT junction_id, lane_name, observed_at, vehicle_count, pcu_value
            FROM traffic_observations
            WHERE junction_id = ? AND lane_name = ?
              AND observed_at >= ? AND observed_at <= ?
            ORDER BY observed_at
            """,
            (
                self.junction_id,
                lane_name,
                self._utc_iso(cutoff),
                self._utc_iso(as_of),
            ),
        ).fetchall()
        return [
            TrafficObservation(
                junction_id=row["junction_id"],
                lane_name=row["lane_name"],
                observed_at=datetime.fromisoformat(row["observed_at"]),
                vehicle_count=row["vehicle_count"],
                pcu_value=row["pcu_value"],
            )
            for row in rows
        ]

    def history_for_lane(
        self, lane_name: str, as_of: datetime | None = None
    ) -> list[TrafficObservation]:
        """Return this junction's lane history within the configured time window."""
        at = as_of or datetime.now(timezone.utc)
        return self._history_for(lane_name, at)

    def _record_observations(
        self,
        observations: Sequence[TrafficObservation],
    ) -> None:
        with self._connection:
            for observation in observations:
                timestamp = self._utc_iso(observation.observed_at)
                latest = self._connection.execute(
                    """
                    SELECT observed_at FROM traffic_observations
                    WHERE junction_id = ? AND lane_name = ?
                    ORDER BY observed_at DESC LIMIT 1
                    """,
                    (observation.junction_id, observation.lane_name),
                ).fetchone()
                if latest is not None and timestamp <= latest["observed_at"]:
                    raise ValueError(
                        "Observation timestamps must increase for each junction and lane."
                    )
                self._connection.execute(
                    """
                    INSERT INTO traffic_observations
                    (junction_id, lane_name, observed_at, vehicle_count, pcu_value)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        observation.junction_id,
                        observation.lane_name,
                        timestamp,
                        observation.vehicle_count,
                        observation.pcu_value,
                    ),
                )
                cutoff = self._utc_iso(
                    observation.observed_at
                    - timedelta(seconds=self.history_window_seconds)
                )
                self._connection.execute(
                    """
                    DELETE FROM traffic_observations
                    WHERE junction_id = ? AND lane_name = ? AND observed_at < ?
                    """,
                    (observation.junction_id, observation.lane_name, cutoff),
                )

    def _smooth(
        self, observations: Sequence[TrafficObservation]
    ) -> list[tuple[datetime, float]]:
        smoothed: list[tuple[datetime, float]] = []
        width = self.smoothing_window_observations
        for index, observation in enumerate(observations):
            start = max(0, index - width + 1)
            recent_values = [item.pcu_value for item in observations[start : index + 1]]
            smoothed.append((observation.observed_at, median(recent_values)))
        return smoothed

    def _evaluate_due_predictions(
        self, observation: TrafficObservation
    ) -> list[ForecastEvaluation]:
        timestamp = self._utc_iso(observation.observed_at)
        with self._connection:
            rows = self._connection.execute(
                """
                SELECT * FROM congestion_predictions
                WHERE junction_id = ? AND lane_name = ?
                  AND actual_at IS NULL AND target_at <= ?
                ORDER BY target_at
                """,
                (observation.junction_id, observation.lane_name, timestamp),
            ).fetchall()
            evaluations: list[ForecastEvaluation] = []
            for row in rows:
                elapsed = (
                    observation.observed_at - datetime.fromisoformat(row["issued_at"])
                ).total_seconds()
                actual_level = self.density_estimator.classify_density(
                    observation.pcu_value
                )
                self._connection.execute(
                    """
                    UPDATE congestion_predictions
                    SET actual_at = ?, actual_elapsed_seconds = ?,
                        actual_pcu = ?, actual_density_level = ?
                    WHERE prediction_id = ?
                    """,
                    (
                        timestamp,
                        elapsed,
                        observation.pcu_value,
                        actual_level,
                        row["prediction_id"],
                    ),
                )
                evaluations.append(
                    ForecastEvaluation(
                        prediction_id=row["prediction_id"],
                        junction_id=row["junction_id"],
                        lane_name=row["lane_name"],
                        issued_at=datetime.fromisoformat(row["issued_at"]),
                        target_at=datetime.fromisoformat(row["target_at"]),
                        actual_at=observation.observed_at,
                        horizon_seconds=row["horizon_seconds"],
                        actual_elapsed_seconds=elapsed,
                        predicted_pcu=row["predicted_pcu"],
                        predicted_density_level=row["predicted_density_level"],
                        actual_pcu=observation.pcu_value,
                        actual_density_level=actual_level,
                        method=row["method"],
                    )
                )
            return evaluations

    def _last_prediction_at(self, lane_name: str) -> datetime | None:
        row = self._connection.execute(
            """
            SELECT MAX(issued_at) AS issued_at
            FROM congestion_predictions
            WHERE junction_id = ? AND lane_name = ?
            """,
            (self.junction_id, lane_name),
        ).fetchone()
        return (
            datetime.fromisoformat(row["issued_at"])
            if row is not None and row["issued_at"] is not None
            else None
        )

    def _store_prediction(
        self,
        forecast: LaneForecast,
    ) -> None:
        if forecast.predicted_pcu is None or forecast.predicted_density_level is None:
            return
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO congestion_predictions
                (prediction_id, junction_id, lane_name, issued_at, target_at,
                 horizon_seconds, predicted_pcu, predicted_density_level,
                 method, observations_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    forecast.junction_id,
                    forecast.lane_name,
                    self._utc_iso(forecast.issued_at),
                    self._utc_iso(forecast.target_at),
                    forecast.horizon_seconds,
                    forecast.predicted_pcu,
                    forecast.predicted_density_level,
                    forecast.method,
                    forecast.observations_used,
                ),
            )

    def observe_and_predict(
        self,
        lane_densities: dict[str, LaneDensity],
        observed_at: datetime,
    ) -> tuple[dict[str, LaneForecast], list[ForecastEvaluation]]:
        """Store current lane observations, evaluate due predictions, and forecast."""
        timestamp = self._utc_iso(observed_at)
        normalized_at = datetime.fromisoformat(timestamp)
        observations: list[TrafficObservation] = []
        for lane_name, density in lane_densities.items():
            if density.lane_name != lane_name:
                raise ValueError("Lane density key must match its lane_name.")
            observations.append(
                TrafficObservation(
                    junction_id=self.junction_id,
                    lane_name=lane_name,
                    observed_at=normalized_at,
                    vehicle_count=density.vehicle_count,
                    pcu_value=density.pcu_score,
                )
            )

        self._record_observations(observations)
        evaluations: list[ForecastEvaluation] = []
        for observation in observations:
            evaluations.extend(self._evaluate_due_predictions(observation))

        forecasts: dict[str, LaneForecast] = {}
        horizon = timedelta(seconds=self.forecast_horizon_seconds)
        target_at = normalized_at + horizon
        for lane_name in lane_densities:
            history = self._history_for(lane_name, normalized_at)
            smoothed = self._smooth(history)
            current_smoothed = smoothed[-1][1] if smoothed else None
            if len(smoothed) < self.minimum_observations:
                forecast = LaneForecast(
                    junction_id=self.junction_id,
                    lane_name=lane_name,
                    issued_at=normalized_at,
                    target_at=target_at,
                    horizon_seconds=self.forecast_horizon_seconds,
                    predicted_pcu=None,
                    predicted_density_level=None,
                    status="insufficient_data",
                    observations_used=len(smoothed),
                    method=self.forecaster.method_name,
                    smoothed_current_pcu=current_smoothed,
                )
            else:
                predicted_pcu = self.forecaster.predict(smoothed, target_at)
                forecast = LaneForecast(
                    junction_id=self.junction_id,
                    lane_name=lane_name,
                    issued_at=normalized_at,
                    target_at=target_at,
                    horizon_seconds=self.forecast_horizon_seconds,
                    predicted_pcu=predicted_pcu,
                    predicted_density_level=self.density_estimator.classify_density(
                        predicted_pcu
                    ),
                    status="estimated",
                    observations_used=len(smoothed),
                    method=self.forecaster.method_name,
                    smoothed_current_pcu=current_smoothed,
                )
                last_prediction_at = self._last_prediction_at(lane_name)
                if (
                    last_prediction_at is None
                    or (normalized_at - last_prediction_at).total_seconds()
                    >= self.prediction_interval_seconds
                ):
                    self._store_prediction(forecast)
            forecasts[lane_name] = forecast
        return forecasts, evaluations

    def recent_evaluations(self, limit: int = 100) -> list[dict[str, str | float]]:
        """Return saved prediction/observation pairs without aggregating accuracy."""
        if type(limit) is not int or limit < 1:
            raise ValueError("Evaluation limit must be a positive integer.")
        rows = self._connection.execute(
            """
            SELECT prediction_id, junction_id, lane_name, issued_at, target_at,
                   actual_at, horizon_seconds, actual_elapsed_seconds,
                   predicted_pcu, predicted_density_level, actual_pcu,
                   actual_density_level, method
            FROM congestion_predictions
            WHERE junction_id = ? AND actual_at IS NOT NULL
            ORDER BY actual_at DESC
            LIMIT ?
            """,
            (self.junction_id, limit),
        ).fetchall()
        return [
            {
                "prediction_id": row["prediction_id"],
                "junction_id": row["junction_id"],
                "lane_name": row["lane_name"],
                "issued_at": row["issued_at"],
                "target_at": row["target_at"],
                "actual_at": row["actual_at"],
                "horizon_seconds": row["horizon_seconds"],
                "actual_elapsed_seconds": row["actual_elapsed_seconds"],
                "predicted_pcu": row["predicted_pcu"],
                "predicted_density_level": row["predicted_density_level"],
                "actual_pcu": row["actual_pcu"],
                "actual_density_level": row["actual_density_level"],
                "method": row["method"],
            }
            for row in rows
        ]

    def prediction_history(
        self, limit: int = 1000
    ) -> list[dict[str, str | float | None]]:
        """Return issued forecasts, including those still awaiting observations."""
        if type(limit) is not int or limit < 1:
            raise ValueError("Prediction history limit must be a positive integer.")
        rows = self._connection.execute(
            self._prediction_history_query(),
            (self.junction_id, limit),
        ).fetchall()
        return self._prediction_history_records(rows)

    @staticmethod
    def _prediction_history_query() -> str:
        return """
            SELECT prediction_id, junction_id, lane_name, issued_at, target_at,
                   actual_at, horizon_seconds, actual_elapsed_seconds,
                   predicted_pcu, predicted_density_level, actual_pcu,
                   actual_density_level, method
            FROM congestion_predictions
            WHERE junction_id = ?
            ORDER BY issued_at DESC
            LIMIT ?
            """

    @staticmethod
    def _prediction_history_records(
        rows: Sequence[sqlite3.Row],
    ) -> list[dict[str, str | float | None]]:
        return [
            {
                "prediction_id": row["prediction_id"],
                "junction_id": row["junction_id"],
                "lane_name": row["lane_name"],
                "issued_at": row["issued_at"],
                "target_at": row["target_at"],
                "actual_at": row["actual_at"],
                "horizon_seconds": row["horizon_seconds"],
                "actual_elapsed_seconds": row["actual_elapsed_seconds"],
                "predicted_pcu": row["predicted_pcu"],
                "predicted_density_level": row["predicted_density_level"],
                "actual_pcu": row["actual_pcu"],
                "actual_density_level": row["actual_density_level"],
                "method": row["method"],
                "observation_status": (
                    "observed" if row["actual_at"] is not None else "awaiting_observation"
                ),
            }
            for row in rows
        ]

    @classmethod
    def load_prediction_history(
        cls,
        database_path: str | Path,
        junction_id: str,
        limit: int = 1000,
    ) -> list[dict[str, str | float | None]]:
        """Read file-backed forecasts without creating or changing the database."""
        if type(limit) is not int or limit < 1:
            raise ValueError("Prediction history limit must be a positive integer.")
        if not isinstance(junction_id, str) or not junction_id.strip():
            raise ValueError("junction_id must be a non-empty string.")
        database = str(database_path)
        if database == ":memory:":
            return []
        path = Path(database)
        if not path.exists():
            return []

        connection = sqlite3.connect(database, timeout=30.0)
        connection.row_factory = sqlite3.Row
        try:
            table = connection.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name = 'congestion_predictions'
                """
            ).fetchone()
            if table is None:
                return []
            rows = connection.execute(
                cls._prediction_history_query(),
                (junction_id.strip(), limit),
            ).fetchall()
            return cls._prediction_history_records(rows)
        finally:
            connection.close()

    def close(self) -> None:
        """Close the backing SQLite connection."""
        self._connection.close()
