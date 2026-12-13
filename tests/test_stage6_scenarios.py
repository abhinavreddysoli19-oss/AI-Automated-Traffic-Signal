"""Stage 6 scenario tests: Low, Medium, and Heavy traffic + polygon caching."""

from src.density_estimator import DensityEstimator
from src.detector import Detection, DetectionResult
from src.lane_counter import LaneCounter
from src.signal_controller import SignalController


def _make_lane_stats_from_counts(
    lane_counts: dict[str, dict[str, int]],
) -> dict[str, "LaneDensity"]:
    """Convert per-lane vehicle class counts into Stage 3 LaneDensity metrics."""
    from src.lane_counter import LaneStats

    estimator = DensityEstimator()
    stats_map = {}
    for lane_name, counts in lane_counts.items():
        stats_map[lane_name] = LaneStats(
            lane_name=lane_name,
            vehicle_count=sum(counts.values()),
            counts_by_class=counts,
            detections=[],
        )
    return estimator.estimate_all(stats_map)


def test_low_traffic_scenario_reduces_green_time_vs_fixed_timer() -> None:
    """In low traffic (<=5 PCU), adaptive controller assigns shorter green than 30s fixed timer."""
    densities = _make_lane_stats_from_counts(
        {
            "Lane 1 (North)": {"car": 2, "motorcycle": 2, "bus": 0, "truck": 0},   # 3.0 PCU
            "Lane 2 (East)": {"car": 1, "motorcycle": 0, "bus": 0, "truck": 0},    # 1.0 PCU
            "Lane 3 (South)": {"car": 0, "motorcycle": 2, "bus": 0, "truck": 0},   # 1.0 PCU
            "Lane 4 (West)": {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},    # 0.0 PCU
        }
    )
    assert all(d.density_level == "Low" for d in densities.values())

    adaptive = SignalController(
        lane_names=list(densities.keys()),
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=1.8,
        fixed_timer_seconds=30,
        mode="adaptive",
    )
    fixed = SignalController(
        lane_names=list(densities.keys()),
        fixed_timer_seconds=30,
        mode="fixed",
    )

    adaptive_snap = adaptive.step(0.0, densities)
    fixed_snap = fixed.step(0.0, densities)

    assert adaptive_snap.active_lane == "Lane 1 (North)"
    assert adaptive_snap.assigned_green_seconds == 15.4
    assert adaptive_snap.assigned_green_seconds < fixed_snap.assigned_green_seconds


def test_medium_traffic_scenario_scales_green_proportionally() -> None:
    """In medium traffic (5-14 PCU), adaptive controller scales green between min and max."""
    densities = _make_lane_stats_from_counts(
        {
            "Lane 1 (North)": {"car": 6, "motorcycle": 4, "bus": 0, "truck": 0},   # 8.0 PCU (Moderate)
            "Lane 2 (East)": {"car": 5, "motorcycle": 2, "bus": 2, "truck": 0},    # 11.0 PCU (Moderate)
            "Lane 3 (South)": {"car": 3, "motorcycle": 4, "bus": 0, "truck": 0},   # 5.0 PCU (Low)
            "Lane 4 (West)": {"car": 4, "motorcycle": 4, "bus": 1, "truck": 0},    # 8.5 PCU (Moderate)
        }
    )
    assert densities["Lane 2 (East)"].density_level == "Moderate"

    ctrl = SignalController(
        lane_names=list(densities.keys()),
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=1.8,
    )
    snap = ctrl.step(0.0, densities)
    assert snap.active_lane == "Lane 2 (East)"
    assert snap.assigned_green_seconds == 29.8  # 10 + 11.0 * 1.8


def test_heavy_traffic_scenario_caps_at_max_green_and_prevents_starvation() -> None:
    """In heavy/severe traffic (>25 PCU), green caps at 60s and minor lanes never starve."""
    densities = _make_lane_stats_from_counts(
        {
            "Lane 1 (North)": {"car": 15, "motorcycle": 10, "bus": 3, "truck": 2},  # 33.5 PCU (Severe)
            "Lane 2 (East)": {"car": 10, "motorcycle": 6, "bus": 2, "truck": 2},   # 24.0 PCU (High)
            "Lane 3 (South)": {"car": 1, "motorcycle": 0, "bus": 0, "truck": 0},   # 1.0 PCU (Low)
            "Lane 4 (West)": {"car": 8, "motorcycle": 4, "bus": 1, "truck": 1},    # 15.5 PCU (High)
        }
    )
    assert densities["Lane 1 (North)"].density_level == "Severe"
    assert densities["Lane 2 (East)"].density_level == "High"

    ctrl = SignalController(
        lane_names=list(densities.keys()),
        min_green_seconds=10,
        max_green_seconds=60,
        base_green_seconds=10,
        seconds_per_pcu=1.8,
        yellow_seconds=3,
        all_red_seconds=1,
        max_skipped_cycles=3,
    )

    served: list[str] = []
    snap = ctrl.step(0.0, densities)
    served.append(snap.active_lane)
    assert snap.active_lane == "Lane 1 (North)"
    assert snap.assigned_green_seconds == 60.0  # Clamped at max_green_seconds

    for _ in range(5):
        full_cycle = snap.remaining_seconds + ctrl.yellow_seconds + ctrl.all_red_seconds
        snap = ctrl.step(full_cycle, densities)
        served.append(snap.active_lane)

    # Even with severe congestion elsewhere, minor Lane 3 (South) gets served
    assert "Lane 3 (South)" in served


def test_lane_counter_caches_pixel_polygons_by_frame_shape() -> None:
    """Repeated polygon lookups for the same frame shape should return cached arrays."""
    counter = LaneCounter(
        lanes={"North": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]}
    )
    first = counter.get_pixel_polygons((540, 960, 3))
    second = counter.get_pixel_polygons((540, 960, 3))
    assert first is second
    res = DetectionResult(
        detections=[Detection(2, "car", 0.9, (50, 50, 100, 100), (75, 100))],
        counts_by_class={"car": 1, "motorcycle": 0, "bus": 0, "truck": 0},
        total_count=1,
    )
    stats, _ = counter.assign_detections(res, (540, 960, 3))
    assert stats["North"].vehicle_count == 1
