"""Indian PCU-weighted traffic density estimation module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.lane_counter import LaneStats
from src.utils import load_config

DEFAULT_PCU_WEIGHTS: dict[str, float] = {
    "motorcycle": 0.5,
    "car": 1.0,
    "bus": 2.5,
    "truck": 3.0,
}

DEFAULT_DENSITY_THRESHOLDS: dict[str, float] = {
    "low_max": 5.0,
    "moderate_max": 14.0,
    "high_max": 25.0,
}


@dataclass(frozen=True)
class LaneDensity:
    """Density metrics for a single traffic lane."""

    lane_name: str
    vehicle_count: int
    counts_by_class: dict[str, int]
    pcu_score: float
    density_level: str


class DensityEstimator:
    """Calculates PCU load and classifies congestion severity per lane."""

    def __init__(
        self,
        pcu_weights: dict[str, float] | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> None:
        self.pcu_weights = (
            {str(k): float(v) for k, v in pcu_weights.items()}
            if pcu_weights is not None
            else dict(DEFAULT_PCU_WEIGHTS)
        )
        raw_thresh = thresholds if thresholds is not None else DEFAULT_DENSITY_THRESHOLDS
        self.low_max = float(raw_thresh.get("low_max", 5.0))
        self.moderate_max = float(raw_thresh.get("moderate_max", 14.0))
        self.high_max = float(raw_thresh.get("high_max", 25.0))

        if not (0.0 <= self.low_max <= self.moderate_max <= self.high_max):
            raise ValueError(
                "Density thresholds must satisfy 0 <= low_max <= moderate_max <= high_max."
            )

    @classmethod
    def from_config(cls, config_path: str | Path = "config/settings.yaml") -> DensityEstimator:
        """Create a DensityEstimator from YAML configuration."""
        cfg = load_config(config_path)
        return cls(
            pcu_weights=cfg.get("pcu_weights", DEFAULT_PCU_WEIGHTS),
            thresholds=cfg.get("density_thresholds", DEFAULT_DENSITY_THRESHOLDS),
        )

    def compute_pcu(self, counts_by_class: dict[str, int]) -> float:
        """Compute total Passenger Car Unit (PCU) load for a vehicle count dict."""
        total = 0.0
        for vehicle_class, count in counts_by_class.items():
            if count <= 0:
                continue
            weight = self.pcu_weights.get(vehicle_class, 1.0)
            total += float(count) * weight
        return round(total, 2)

    def classify_density(self, pcu_score: float) -> str:
        """Classify congestion severity based on PCU thresholds."""
        if pcu_score <= self.low_max:
            return "Low"
        if pcu_score <= self.moderate_max:
            return "Moderate"
        if pcu_score <= self.high_max:
            return "High"
        return "Severe"

    def estimate_lane(self, lane_stats: LaneStats) -> LaneDensity:
        """Estimate PCU score and density level for one lane."""
        pcu_score = self.compute_pcu(lane_stats.counts_by_class)
        density_level = self.classify_density(pcu_score)
        return LaneDensity(
            lane_name=lane_stats.lane_name,
            vehicle_count=lane_stats.vehicle_count,
            counts_by_class=dict(lane_stats.counts_by_class),
            pcu_score=pcu_score,
            density_level=density_level,
        )

    def estimate_all(self, lane_stats_map: dict[str, LaneStats]) -> dict[str, LaneDensity]:
        """Estimate density metrics for all lanes in a frame."""
        return {
            lane_name: self.estimate_lane(stats)
            for lane_name, stats in lane_stats_map.items()
        }

    @staticmethod
    def get_busiest_lane(densities: dict[str, LaneDensity]) -> LaneDensity | None:
        """Return the lane with the highest PCU load (tie-broken by vehicle count)."""
        if not densities:
            return None
        return max(
            densities.values(),
            key=lambda item: (item.pcu_score, item.vehicle_count),
        )
