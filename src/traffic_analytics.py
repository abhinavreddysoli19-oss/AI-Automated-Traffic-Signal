"""Pure calculations and CSV formatting for the Streamlit traffic dashboard."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import csv
import io
import math
from typing import Iterable, Mapping, Sequence


MIN_FORECAST_PAIRS = 5


def observation_status(
    observed_at: datetime | str | None,
    now: datetime,
    stale_after_seconds: float,
) -> str:
    """Classify an observation as available, stale, or unavailable."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    if (
        isinstance(stale_after_seconds, bool)
        or not math.isfinite(float(stale_after_seconds))
        or stale_after_seconds < 0
    ):
        raise ValueError("stale_after_seconds must be finite and non-negative.")
    if observed_at is None:
        return "UNAVAILABLE"
    try:
        timestamp = (
            datetime.fromisoformat(observed_at)
            if isinstance(observed_at, str)
            else observed_at
        )
    except ValueError:
        return "UNAVAILABLE"
    if (
        not isinstance(timestamp, datetime)
        or timestamp.tzinfo is None
        or timestamp.utcoffset() is None
    ):
        return "UNAVAILABLE"
    age = (now.astimezone(timezone.utc) - timestamp.astimezone(timezone.utc)).total_seconds()
    if age < 0:
        return "UNAVAILABLE"
    return "STALE" if age > stale_after_seconds else "AVAILABLE"


def build_junction_summary_rows(
    junction_ids: Sequence[str],
    latest_observations: Mapping[str, Mapping[str, object]],
    now: datetime,
    stale_after_seconds: float,
) -> list[dict[str, object]]:
    """Summarize only fresh junction samples; missing/stale values stay unavailable."""
    severity = {"Low": 0, "Moderate": 1, "High": 2, "Severe": 3}
    rows: list[dict[str, object]] = []
    for junction_id in junction_ids:
        observation = latest_observations.get(junction_id)
        observed_at = observation.get("observed_at") if observation else None
        status = observation_status(observed_at, now, stale_after_seconds)
        row: dict[str, object] = {
            "Junction": junction_id,
            "Data status": status,
            "Observed at (UTC)": (
                observed_at.isoformat()
                if isinstance(observed_at, datetime)
                else observed_at
            ),
            "Vehicles in sample": None,
            "Total PCU": None,
            "Worst lane congestion": "Unavailable",
            "Active signal": "Unavailable",
            "Mode": "Unavailable",
        }
        if status != "AVAILABLE" or observation is None:
            rows.append(row)
            continue

        lane_metrics = observation.get("lane_metrics", [])
        if not isinstance(lane_metrics, list) or not all(
            isinstance(lane, Mapping) for lane in lane_metrics
        ):
            raise ValueError("lane_metrics must be a list.")
        pcu_total = sum(float(lane["PCU"]) for lane in lane_metrics)
        levels = [
            str(lane["Density"])
            for lane in lane_metrics
            if str(lane.get("Density", "")) in severity
        ]
        worst_level = max(levels, key=severity.__getitem__) if levels else "Unavailable"
        signal = observation.get("signal")
        if not isinstance(signal, Mapping):
            signal = {}
        phase = signal.get("phase")
        active_lane = signal.get("active_lane")
        row.update(
            {
                "Vehicles in sample": int(observation["vehicle_count"]),
                "Total PCU": round(pcu_total, 2),
                "Worst lane congestion": worst_level,
                "Active signal": (
                    f"{phase} — {active_lane}"
                    if phase and active_lane
                    else str(phase or "Unavailable")
                ),
                "Mode": str(signal.get("mode") or "Unavailable").upper(),
            }
        )
        rows.append(row)
    return rows


def estimate_lane_red_delay(
    cycle_records: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Estimate mean signal red delay from complete same-run green-start intervals.

    Assumes arrivals are uniformly distributed throughout a signal cycle and
    excludes queueing, vehicle trajectories, and other causes of delay.
    """
    grouped: dict[tuple[str, str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for record in cycle_records:
        junction_id = str(record["junction_id"])
        run_id = str(record["run_id"])
        lane_name = str(record.get("lane_name", record.get("Green Lane", "")))
        if not lane_name:
            raise ValueError("Cycle record must include lane_name or Green Lane.")
        mode = str(record["mode"]).upper()
        elapsed = float(record["simulation_elapsed_seconds"])
        green = float(record["duration_seconds"])
        grouped[(junction_id, run_id, lane_name, mode)].append((elapsed, green))

    estimates: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for (junction_id, _, lane_name, mode), intervals in grouped.items():
        intervals.sort()
        for index in range(len(intervals) - 1):
            start, green = intervals[index]
            next_start = intervals[index + 1][0]
            cycle_length = next_start - start
            red_length = cycle_length - green
            if cycle_length <= 0 or red_length < 0:
                continue
            estimates[(junction_id, lane_name, mode)].append(
                (red_length * red_length) / (2.0 * cycle_length)
            )

    result: list[dict[str, object]] = []
    for (junction_id, lane_name, mode), values in sorted(estimates.items()):
        result.append(
            {
                "Junction": junction_id,
                "Lane": lane_name,
                "Mode": mode,
                "Estimate status": "ESTIMATED",
                "Mean red-delay estimate (s)": round(sum(values) / len(values), 2),
                "Completed intervals": len(values),
            }
        )
    return result


def count_matched_traffic_samples(
    observations: Iterable[Mapping[str, object]],
) -> int:
    """Count same-junction, same-clip, same-frame lane samples seen in both modes."""
    grouped = _group_mode_observations(observations)
    return len(set(grouped["FIXED"]) & set(grouped["ADAPTIVE"]))


def summarize_matched_traffic_samples(
    observations: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Compare measured PCU only over source/frame/lane keys shared by both modes."""
    grouped = _group_mode_observations(observations)
    common_keys = set(grouped["FIXED"]) & set(grouped["ADAPTIVE"])
    matched_count = len(common_keys)
    rows: list[dict[str, object]] = []
    for mode in ("FIXED", "ADAPTIVE"):
        sample_means = [
            sum(grouped[mode][key]) / len(grouped[mode][key])
            for key in sorted(common_keys)
            if grouped[mode][key]
        ]
        rows.append(
            {
                "Mode": mode,
                "Matched samples": matched_count,
                "PCU samples represented": len(sample_means),
                "Mean calculated PCU on matched samples": (
                    round(sum(sample_means) / len(sample_means), 2)
                    if sample_means
                    else None
                ),
            }
        )
    return rows


def _group_mode_observations(
    observations: Iterable[Mapping[str, object]],
) -> dict[str, dict[tuple[str, str, int, str], list[float]]]:
    grouped: dict[str, dict[tuple[str, str, int, str], list[float]]] = {
        "FIXED": defaultdict(list),
        "ADAPTIVE": defaultdict(list),
    }
    for observation in observations:
        mode = str(observation.get("mode", "")).upper()
        if mode not in grouped:
            continue
        key = (
            str(observation["junction_id"]),
            str(observation["source_key"]),
            int(observation["frame_index"]),
            str(observation["lane_name"]),
        )
        if observation.get("pcu") is not None:
            grouped[mode][key].append(float(observation["pcu"]))
        else:
            grouped[mode].setdefault(key, [])
    return grouped


def calculate_forecast_metrics(
    records: Iterable[Mapping[str, object]],
    minimum_pairs: int = MIN_FORECAST_PAIRS,
) -> dict[str, float | int | None]:
    """Calculate MAE/RMSE only for sufficiently many observed forecast pairs."""
    if type(minimum_pairs) is not int or minimum_pairs < 1:
        raise ValueError("minimum_pairs must be a positive integer.")
    errors: list[float] = []
    for record in records:
        predicted = record.get("predicted_pcu")
        actual = record.get("actual_pcu")
        if predicted is None or actual is None:
            continue
        errors.append(float(predicted) - float(actual))
    if len(errors) < minimum_pairs:
        return {
            "paired_observations": len(errors),
            "minimum_pairs": minimum_pairs,
            "mae_pcu": None,
            "rmse_pcu": None,
        }
    return {
        "paired_observations": len(errors),
        "minimum_pairs": minimum_pairs,
        "mae_pcu": round(sum(abs(error) for error in errors) / len(errors), 3),
        "rmse_pcu": round(math.sqrt(sum(error * error for error in errors) / len(errors)), 3),
    }


def records_to_csv_bytes(
    records: Iterable[Mapping[str, object]],
    fieldnames: Sequence[str],
) -> bytes:
    """Serialize report records with stable headers, including for empty reports."""
    if not fieldnames or len(set(fieldnames)) != len(fieldnames):
        raise ValueError("CSV fieldnames must be non-empty and unique.")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(fieldnames), extrasaction="raise")
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue().encode("utf-8")
