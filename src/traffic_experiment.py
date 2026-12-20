"""Controlled fixed-time versus adaptive signal experiments."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping
from uuid import uuid4

from src.density_estimator import LaneDensity
from src.signal_controller import SignalController, SignalSnapshot
from src.traffic_analytics import estimate_lane_red_delay, records_to_csv_bytes


@dataclass(frozen=True)
class TrafficObservation:
    """One video frame's shared detection and lane-demand observation."""

    junction_id: str
    video_identifier: str
    frame_index: int
    video_timestamp_seconds: float
    elapsed_seconds: float
    observed_at: datetime
    detected_vehicle_count: int | None
    lane_densities: Mapping[str, LaneDensity] | None


def identify_video(video_path: str | Path) -> str:
    """Return a content-based identifier for one video file."""
    digest = hashlib.sha256()
    with Path(video_path).open("rb") as video_file:
        for chunk in iter(lambda: video_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def percentage_difference(
    fixed_value: float | int | None,
    adaptive_value: float | int | None,
) -> float | None:
    """Return absolute percentage change from fixed mode; undefined at a zero baseline."""
    if fixed_value is None or adaptive_value is None:
        return None
    fixed = float(fixed_value)
    adaptive = float(adaptive_value)
    if not math.isfinite(fixed) or not math.isfinite(adaptive) or fixed == 0.0:
        return None
    return round(abs(adaptive - fixed) / abs(fixed) * 100.0, 2)


def signed_percentage_change(
    baseline_value: float | int | None,
    comparison_value: float | int | None,
) -> float | None:
    """Return signed percentage change from baseline; undefined for a zero baseline."""
    if baseline_value is None or comparison_value is None:
        return None
    baseline = float(baseline_value)
    comparison = float(comparison_value)
    if not math.isfinite(baseline) or not math.isfinite(comparison) or baseline == 0.0:
        return None
    return round((comparison - baseline) / abs(baseline) * 100.0, 2)


def _absolute_difference(
    fixed_value: float | int | None,
    adaptive_value: float | int | None,
) -> float | None:
    if fixed_value is None or adaptive_value is None:
        return None
    return round(abs(float(adaptive_value) - float(fixed_value)), 2)


def _controller_settings(
    settings: Mapping[str, object],
) -> dict[str, float]:
    defaults: dict[str, object] = {
        "min_green_seconds": 10.0,
        "max_green_seconds": 60.0,
        "base_green_seconds": 10.0,
        "seconds_per_pcu": 1.8,
        "yellow_seconds": 3.0,
        "all_red_seconds": 1.0,
        "fixed_timer_seconds": 30.0,
    }
    return {
        key: float(settings.get(key, default))
        for key, default in defaults.items()
    }


def _make_controller(
    lane_names: list[str],
    settings: Mapping[str, object],
    mode: str,
    junction_id: str,
) -> SignalController:
    return SignalController(
        lane_names=lane_names,
        mode=mode,
        junction_id=junction_id,
        **_controller_settings(settings),
    )


def _record_green_start(
    snapshot: SignalSnapshot,
    mode: str,
    junction_id: str,
    experiment_id: str,
    elapsed_seconds: float,
    lane_densities: Mapping[str, LaneDensity],
    records: list[dict[str, object]],
) -> None:
    lane_name = snapshot.active_lane
    lane_density = lane_densities.get(lane_name)
    records.append(
        {
            "junction_id": junction_id,
            "run_id": f"{experiment_id}-{mode}",
            "mode": mode,
            "lane_name": lane_name,
            "simulation_elapsed_seconds": round(elapsed_seconds, 6),
            "duration_seconds": round(snapshot.assigned_green_seconds, 2),
            "lane_pcu": lane_density.pcu_score if lane_density is not None else None,
            "Cycle": snapshot.cycle_count,
        }
    )


def _advance_controller(
    controller: SignalController,
    elapsed_seconds: float,
    lane_densities: Mapping[str, LaneDensity],
    mode: str,
    junction_id: str,
    experiment_id: str,
    start_elapsed_seconds: float,
    records: list[dict[str, object]],
) -> None:
    """Advance exactly across phase boundaries so no green grant is missed."""
    remaining = elapsed_seconds
    offset = 0.0
    iterations = 0
    while remaining > 1e-9:
        iterations += 1
        if iterations > 100_000:
            raise RuntimeError("Signal experiment exceeded the phase-transition limit.")

        before_cycle = controller.cycle_count
        phase_remaining = max(0.0, controller.remaining_seconds)
        delta = min(remaining, phase_remaining) if phase_remaining > 1e-9 else min(
            remaining,
            controller.min_green_seconds,
        )
        if delta <= 0.0:
            raise RuntimeError("Signal controller cannot advance with the current settings.")
        snapshot = controller.step(delta, lane_densities)
        offset += delta
        remaining = max(0.0, remaining - delta)
        if snapshot.cycle_count > before_cycle:
            if snapshot.phase != "GREEN":
                raise RuntimeError("A signal cycle advanced without a green phase.")
            _record_green_start(
                snapshot,
                mode,
                junction_id,
                experiment_id,
                start_elapsed_seconds + offset,
                lane_densities,
                records,
            )


def _mode_metrics(
    mode: str,
    lane_names: list[str],
    detected_vehicle_total: int | None,
    lane_vehicle_totals: Mapping[str, int | None],
    lane_pcu_totals: Mapping[str, float | None],
    green_records: list[dict[str, object]],
    completed_intervals: list[tuple[str, float, float]],
) -> dict[str, object]:
    records_for_mode = [record for record in green_records if record["mode"] == mode]
    green_seconds: dict[str, float] = {lane: 0.0 for lane in lane_names}
    green_counts: dict[str, int] = {lane: 0 for lane in lane_names}
    for record in records_for_mode:
        lane_name = str(record["lane_name"])
        green_seconds[lane_name] += float(record["duration_seconds"])
        green_counts[lane_name] += 1

    mode_intervals = [
        interval for interval in completed_intervals if interval[0] == mode
    ]
    delay_rows = estimate_lane_red_delay(
        record
        for record in green_records
        if record["mode"] == mode
    )
    delay_count = sum(int(row["Completed intervals"]) for row in delay_rows)
    average_red_delay = (
        round(
            sum(
                float(row["Mean red-delay estimate (s)"])
                * int(row["Completed intervals"])
                for row in delay_rows
            )
            / delay_count,
            2,
        )
        if delay_count
        else None
    )
    lane_red_delay = {
        str(row["Lane"]): row["Mean red-delay estimate (s)"]
        for row in delay_rows
    }
    return {
        "total_detected_vehicles": detected_vehicle_total,
        "detected_vehicle_observation_samples": None,
        "total_pcu": (
            round(sum(float(value) for value in lane_pcu_totals.values()), 2)
            if lane_pcu_totals and all(
                value is not None for value in lane_pcu_totals.values()
            )
            else None
        ),
        "lane_vehicle_counts": dict(lane_vehicle_totals),
        "lane_pcu_demand": dict(lane_pcu_totals),
        "total_green_seconds_by_lane": {
            lane: round(green_seconds[lane], 2) for lane in lane_names
        },
        "total_assigned_green_seconds": (
            round(sum(green_seconds.values()), 2) if records_for_mode else None
        ),
        "average_green_seconds_by_lane": {
            lane: (
                round(green_seconds[lane] / green_counts[lane], 2)
                if green_counts[lane]
                else None
            )
            for lane in lane_names
        },
        "green_grants_by_lane": dict(green_counts),
        "completed_signal_cycles": len(mode_intervals),
        "average_signal_cycle_duration_seconds": (
            round(sum(interval[1] for interval in mode_intervals) / len(mode_intervals), 2)
            if mode_intervals
            else None
        ),
        "estimated_red_delay_seconds": average_red_delay,
        "estimated_red_delay_by_lane": {
            lane: lane_red_delay.get(lane) for lane in lane_names
        },
        "demand_alignment_mean_absolute_share_error": None,
    }


def _share_error(
    lane_names: list[str],
    demand: Mapping[str, float | int | None],
    green: Mapping[str, float],
) -> float | None:
    if any(demand.get(lane) is None for lane in lane_names):
        return None
    demand_total = sum(float(demand[lane]) for lane in lane_names)
    green_total = sum(float(green[lane]) for lane in lane_names)
    if demand_total <= 0.0 or green_total <= 0.0:
        return None
    return round(
        sum(
            abs(
                float(demand[lane]) / demand_total
                - float(green[lane]) / green_total
            )
            for lane in lane_names
        )
        / len(lane_names),
        4,
    )


def _interpretation(
    experiment_id: str,
    junction_id: str,
    video_name: str,
    frame_count: int,
    metrics: Mapping[str, Mapping[str, object]],
    closer_mode: str | None,
) -> str:
    if not frame_count:
        return "No video frames were processed; performance metrics are unavailable."
    fixed = metrics["fixed"]
    adaptive = metrics["adaptive"]
    delay_fixed = fixed["estimated_red_delay_seconds"]
    delay_adaptive = adaptive["estimated_red_delay_seconds"]
    delay_text = (
        f"Estimated red delay was {delay_fixed:.2f}s for fixed and "
        f"{delay_adaptive:.2f}s for adaptive."
        if delay_fixed is not None and delay_adaptive is not None
        else "Estimated red delay is unavailable for at least one mode because no complete lane cycle was observed."
    )
    alignment_text = (
        (
            "Fixed and adaptive allocations had the same mean absolute difference "
            "between lane green shares and observed PCU shares."
            if closer_mode == "tie"
            else f"{closer_mode.capitalize()} allocation had the lower mean absolute difference "
            "between lane green shares and observed PCU shares."
        )
        if closer_mode
        else "Closeness to observed PCU demand is unavailable because demand or green allocations were insufficient."
    )
    return (
        f"Experiment {experiment_id} replayed {frame_count} frame observations from "
        f"{video_name} at {junction_id} into both controllers. {alignment_text} "
        f"{delay_text} Green time is scheduled allocation, not measured vehicle throughput "
        "or waiting time; the final scheduled grant may extend beyond the last processed "
        "frame. Detected counts are cumulative frame detections, not unique tracked vehicles."
    )


def run_fixed_adaptive_experiment(
    observations: Iterable[TrafficObservation],
    *,
    junction_id: str,
    video_identifier: str,
    video_name: str,
    lane_names: list[str],
    signal_settings: Mapping[str, object],
    experiment_id: str | None = None,
) -> dict[str, object]:
    """Replay one observation stream into fresh fixed and adaptive controllers."""
    if not junction_id.strip() or not video_identifier.strip():
        raise ValueError("Junction ID and video identifier must be non-empty.")
    if not lane_names or len(set(lane_names)) != len(lane_names):
        raise ValueError("Experiment lane names must be non-empty and unique.")

    current_experiment_id = experiment_id or uuid4().hex
    settings = _controller_settings(signal_settings)
    started_at = datetime.now(timezone.utc)
    controllers = {
        mode: _make_controller(lane_names, settings, mode, junction_id)
        for mode in ("fixed", "adaptive")
    }

    total_detected = 0
    detected_samples = 0
    missing_detection_samples = 0
    lane_vehicle_sums = {lane: 0 for lane in lane_names}
    lane_vehicle_samples = {lane: 0 for lane in lane_names}
    lane_pcu_sums = {lane: 0.0 for lane in lane_names}
    lane_pcu_samples = {lane: 0 for lane in lane_names}
    missing_lane_observation_frames = 0
    last_control_densities: dict[str, LaneDensity] = {}
    green_records: list[dict[str, object]] = []
    seen_frames: set[int] = set()
    frame_count = 0
    first_frame_index: int | None = None
    last_frame_index = 0
    last_video_timestamp: float | None = None
    first_video_timestamp: float | None = None
    first_observed_at: datetime | None = None
    last_observed_at: datetime | None = None
    simulation_elapsed = 0.0

    for observation in observations:
        if observation.junction_id != junction_id:
            raise ValueError("Experiment observations contain a different junction ID.")
        if observation.video_identifier != video_identifier:
            raise ValueError("Experiment observations contain a different video identifier.")
        if observation.frame_index <= 0 or observation.frame_index in seen_frames:
            raise ValueError("Frame indices must be positive and unique within an experiment.")
        if observation.frame_index <= last_frame_index:
            raise ValueError("Experiment frame indices must be strictly increasing.")
        if (
            not math.isfinite(float(observation.video_timestamp_seconds))
            or observation.video_timestamp_seconds < 0
            or (
                last_video_timestamp is not None
                and observation.video_timestamp_seconds < last_video_timestamp
            )
        ):
            raise ValueError("Video timestamps must be finite, non-negative, and monotonic.")
        elapsed = float(observation.elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("Observation elapsed time must be finite and non-negative.")
        if (
            observation.observed_at.tzinfo is None
            or observation.observed_at.utcoffset() is None
        ):
            raise ValueError("Observation timestamps must be timezone-aware.")
        if observation.detected_vehicle_count is not None:
            if (
                type(observation.detected_vehicle_count) is not int
                or observation.detected_vehicle_count < 0
            ):
                raise ValueError("Detected vehicle counts must be non-negative integers.")
            total_detected += int(observation.detected_vehicle_count)
            detected_samples += 1
        else:
            missing_detection_samples += 1

        observed_densities = observation.lane_densities or {}
        if set(observed_densities) != set(lane_names):
            missing_lane_observation_frames += 1
        unknown_lanes = set(observed_densities) - set(lane_names)
        if unknown_lanes:
            raise ValueError(f"Observation contains unconfigured lanes: {sorted(unknown_lanes)}")
        for lane_name, density in observed_densities.items():
            if density.lane_name != lane_name:
                raise ValueError("Lane density keys must match their lane names.")
            lane_vehicle_sums[lane_name] += density.vehicle_count
            lane_vehicle_samples[lane_name] += 1
            lane_pcu_sums[lane_name] += density.pcu_score
            lane_pcu_samples[lane_name] += 1
            last_control_densities[lane_name] = density

        control_densities = dict(last_control_densities)
        if frame_count == 0:
            first_frame_index = observation.frame_index
            initial_snapshots = {
                mode: controller.initialize_from_densities(
                    control_densities,
                    initial_lane=lane_names[0],
                )
                for mode, controller in controllers.items()
            }
            for mode, snapshot in initial_snapshots.items():
                _record_green_start(
                    snapshot,
                    mode,
                    junction_id,
                    current_experiment_id,
                    0.0,
                    control_densities,
                    green_records,
                )

        for mode, controller in controllers.items():
            _advance_controller(
                controller,
                elapsed,
                control_densities,
                mode,
                junction_id,
                current_experiment_id,
                simulation_elapsed,
                green_records,
            )

        frame_count += 1
        seen_frames.add(observation.frame_index)
        last_frame_index = observation.frame_index
        last_video_timestamp = float(observation.video_timestamp_seconds)
        first_video_timestamp = (
            last_video_timestamp
            if first_video_timestamp is None
            else first_video_timestamp
        )
        first_observed_at = first_observed_at or observation.observed_at
        last_observed_at = observation.observed_at
        simulation_elapsed += elapsed

    lane_vehicle_totals: dict[str, int | None] = {
        lane: (
            lane_vehicle_sums[lane]
            if frame_count and lane_vehicle_samples[lane] == frame_count
            else None
        )
        for lane in lane_names
    }
    lane_pcu_totals: dict[str, float | None] = {
        lane: (
            round(lane_pcu_sums[lane], 2)
            if frame_count and lane_pcu_samples[lane] == frame_count
            else None
        )
        for lane in lane_names
    }
    complete_vehicle_total = (
        total_detected
        if frame_count and detected_samples == frame_count
        else None
    )

    intervals: list[tuple[str, float, float]] = []
    starts_by_mode_lane: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for record in green_records:
        starts_by_mode_lane[(str(record["mode"]), str(record["lane_name"]))].append(
            (
                float(record["simulation_elapsed_seconds"]),
                float(record["duration_seconds"]),
            )
        )
    for (mode, _lane_name), starts in starts_by_mode_lane.items():
        starts.sort(key=lambda item: item[0])
        for (start, green_seconds), (next_start, _) in zip(starts, starts[1:]):
            cycle_length = next_start - start
            if cycle_length > 0.0 and cycle_length >= green_seconds:
                intervals.append((mode, cycle_length, start))

    mode_metrics = {
        mode: _mode_metrics(
            mode,
            lane_names,
            complete_vehicle_total,
            lane_vehicle_totals,
            lane_pcu_totals,
            green_records,
            intervals,
        )
        for mode in ("fixed", "adaptive")
    }
    for mode in ("fixed", "adaptive"):
        mode_metrics[mode]["detected_vehicle_observation_samples"] = detected_samples
        mode_metrics[mode]["missing_detection_observation_frames"] = (
            missing_detection_samples
        )
        mode_metrics[mode]["missing_lane_observation_frames"] = (
            missing_lane_observation_frames
        )
        mode_metrics[mode]["lane_observation_samples_by_lane"] = dict(
            lane_pcu_samples
        )
        mode_metrics[mode]["demand_alignment_mean_absolute_share_error"] = _share_error(
            lane_names,
            lane_pcu_totals,
            mode_metrics[mode]["total_green_seconds_by_lane"],
        )
        if not frame_count:
            mode_metrics[mode]["completed_signal_cycles"] = None

    fixed_error = mode_metrics["fixed"]["demand_alignment_mean_absolute_share_error"]
    adaptive_error = mode_metrics["adaptive"]["demand_alignment_mean_absolute_share_error"]
    if fixed_error is None or adaptive_error is None:
        closer_mode = None
    elif fixed_error < adaptive_error:
        closer_mode = "fixed"
    elif adaptive_error < fixed_error:
        closer_mode = "adaptive"
    else:
        closer_mode = "tie"

    lane_rows: list[dict[str, object]] = []
    for lane in lane_names:
        fixed_green = mode_metrics["fixed"]["total_green_seconds_by_lane"][lane]
        adaptive_green = mode_metrics["adaptive"]["total_green_seconds_by_lane"][lane]
        lane_vehicles = lane_vehicle_totals[lane]
        lane_pcu = lane_pcu_totals[lane]
        lane_rows.append(
            {
                "Lane": lane,
                "Lane data status": (
                    "COMPLETE"
                    if lane_pcu_samples[lane] == frame_count and frame_count
                    else "INCOMPLETE"
                    if lane_pcu_samples[lane]
                    else "UNAVAILABLE"
                ),
                "Detected vehicles (frame detections)": lane_vehicle_totals[lane],
                "Observed PCU demand": lane_pcu_totals[lane],
                "Lane observation samples": lane_pcu_samples[lane],
                "Fixed observed vehicle detections": lane_vehicles,
                "Adaptive observed vehicle detections": lane_vehicles,
                "Vehicle detection difference": _absolute_difference(
                    lane_vehicles, lane_vehicles
                ),
                "Vehicle detection difference (%)": percentage_difference(
                    lane_vehicles, lane_vehicles
                ),
                "Fixed observed PCU demand": lane_pcu,
                "Adaptive observed PCU demand": lane_pcu,
                "PCU demand difference": _absolute_difference(lane_pcu, lane_pcu),
                "PCU demand difference (%)": percentage_difference(lane_pcu, lane_pcu),
                "Fixed assigned green (s)": fixed_green if frame_count else None,
                "Adaptive assigned green (s)": adaptive_green if frame_count else None,
                "Absolute green-time difference (s)": (
                    _absolute_difference(fixed_green, adaptive_green)
                    if frame_count
                    else None
                ),
                "Green-time difference (%)": (
                    percentage_difference(fixed_green, adaptive_green)
                    if frame_count
                    else None
                ),
                "More green allocated": (
                    "Fixed"
                    if fixed_green > adaptive_green
                    else "Adaptive"
                    if adaptive_green > fixed_green
                    else "Equal"
                )
                if frame_count
                else "Unavailable",
                "Fixed average green duration (s)": mode_metrics["fixed"][
                    "average_green_seconds_by_lane"
                ][lane],
                "Adaptive average green duration (s)": mode_metrics["adaptive"][
                    "average_green_seconds_by_lane"
                ][lane],
                "Average green duration difference (s)": _absolute_difference(
                    mode_metrics["fixed"]["average_green_seconds_by_lane"][lane],
                    mode_metrics["adaptive"]["average_green_seconds_by_lane"][lane],
                ),
                "Average green duration difference (%)": percentage_difference(
                    mode_metrics["fixed"]["average_green_seconds_by_lane"][lane],
                    mode_metrics["adaptive"]["average_green_seconds_by_lane"][lane],
                ),
                "Fixed green grants": mode_metrics["fixed"]["green_grants_by_lane"][lane],
                "Adaptive green grants": mode_metrics["adaptive"]["green_grants_by_lane"][lane],
                "Fixed estimated red delay (s)": mode_metrics["fixed"][
                    "estimated_red_delay_by_lane"
                ][lane],
                "Adaptive estimated red delay (s)": mode_metrics["adaptive"][
                    "estimated_red_delay_by_lane"
                ][lane],
                "Estimated red-delay difference (s)": _absolute_difference(
                    mode_metrics["fixed"]["estimated_red_delay_by_lane"][lane],
                    mode_metrics["adaptive"]["estimated_red_delay_by_lane"][lane],
                ),
                "Estimated red-delay difference (%)": percentage_difference(
                    mode_metrics["fixed"]["estimated_red_delay_by_lane"][lane],
                    mode_metrics["adaptive"]["estimated_red_delay_by_lane"][lane],
                ),
                "Fixed demand-share error": fixed_error,
                "Adaptive demand-share error": adaptive_error,
            }
        )

    metric_names = (
        "total_detected_vehicles",
        "total_pcu",
        "total_assigned_green_seconds",
        "completed_signal_cycles",
        "average_signal_cycle_duration_seconds",
        "estimated_red_delay_seconds",
    )
    comparisons = []
    for metric_name in metric_names:
        fixed_value = mode_metrics["fixed"][metric_name]
        adaptive_value = mode_metrics["adaptive"][metric_name]
        comparisons.append(
            {
                "Metric": metric_name,
                "Fixed": fixed_value,
                "Adaptive": adaptive_value,
                "Absolute difference": _absolute_difference(fixed_value, adaptive_value),
                "Percentage difference from fixed (%)": percentage_difference(
                    fixed_value, adaptive_value
                ),
            }
        )

    completed_at = datetime.now(timezone.utc)
    settings_record = {
        **signal_settings,
        **settings,
        "lane_names": list(lane_names),
        "initial_lane": lane_names[0],
        "initial_phase": "GREEN",
        "initial_elapsed_seconds": 0.0,
        "signal_time_scale": signal_settings.get("signal_time_scale"),
        "frame_skip": signal_settings.get("frame_skip"),
        "resize_width": signal_settings.get("resize_width"),
        "max_frames": signal_settings.get("max_frames"),
        "emergency_input": "disabled for isolated experiment",
        "missing_observation_policy": (
            "Previously observed lane PCU is carried forward for controller decisions; "
            "a lane with no prior value is omitted and treated as zero by the controller."
        ),
    }
    return {
        "experiment_id": current_experiment_id,
        "status": "COMPLETED" if frame_count else "NO DATA",
        "junction_id": junction_id,
        "video_identifier": video_identifier,
        "video_name": video_name,
        "frame_count": frame_count,
        "first_frame_index": first_frame_index,
        "last_frame_index": last_frame_index if frame_count else None,
        "first_video_timestamp_seconds": first_video_timestamp,
        "last_video_timestamp_seconds": last_video_timestamp,
        "first_observed_at_utc": (
            first_observed_at.astimezone(timezone.utc).isoformat()
            if first_observed_at
            else None
        ),
        "last_observed_at_utc": (
            last_observed_at.astimezone(timezone.utc).isoformat()
            if last_observed_at
            else None
        ),
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "simulation_duration_seconds": round(simulation_elapsed, 3),
        "detected_vehicle_observation_samples": detected_samples,
        "missing_detection_observation_frames": missing_detection_samples,
        "missing_lane_observation_frames": missing_lane_observation_frames,
        "lane_observation_samples_by_lane": dict(lane_pcu_samples),
        "signal_settings": settings_record,
        "mode_results": mode_metrics,
        "comparisons": comparisons,
        "lane_results": lane_rows,
        "demand_closer_mode": closer_mode,
        "green_start_records": green_records,
        "interpretation": _interpretation(
            current_experiment_id,
            junction_id,
            video_name,
            frame_count,
            mode_metrics,
            closer_mode,
        ),
        "red_delay_assumptions": (
            "Estimated mean red delay uses complete intervals between same-lane green "
            "starts and assumes uniformly distributed arrivals. It excludes queues, "
            "vehicle trajectories, and non-signal delay; it is not measured waiting time."
        ),
        "green_allocation_assumption": (
            "Assigned green sums the full scheduled duration of each green phase started "
            "during the experiment, including a final phase that may extend beyond the "
            "last processed frame."
        ),
    }


EXPERIMENT_CSV_FIELDS = [
    "record_type",
    "experiment_id",
    "status",
    "junction_id",
    "video_identifier",
    "video_name",
    "frame_count",
    "first_frame_index",
    "last_frame_index",
    "first_video_timestamp_seconds",
    "last_video_timestamp_seconds",
    "first_observed_at_utc",
    "last_observed_at_utc",
    "started_at_utc",
    "completed_at_utc",
    "simulation_duration_seconds",
    "detected_vehicle_observation_samples",
    "missing_detection_observation_frames",
    "missing_lane_observation_frames",
    "lane_observation_samples_by_lane_json",
    "signal_settings_json",
    "mode",
    "metric",
    "lane",
    "lane_data_status",
    "observed_vehicle_count",
    "observed_pcu_demand",
    "lane_observation_samples",
    "fixed_observed_vehicle_detections",
    "adaptive_observed_vehicle_detections",
    "vehicle_detection_difference",
    "vehicle_detection_difference_percent",
    "fixed_observed_pcu_demand",
    "adaptive_observed_pcu_demand",
    "pcu_demand_difference",
    "pcu_demand_difference_percent",
    "fixed_value",
    "adaptive_value",
    "absolute_difference",
    "percentage_difference_from_fixed",
    "more_green_allocated",
    "fixed_average_green_seconds",
    "adaptive_average_green_seconds",
    "average_green_duration_difference_seconds",
    "average_green_duration_difference_percent",
    "fixed_green_grants",
    "adaptive_green_grants",
    "fixed_estimated_red_delay_seconds",
    "adaptive_estimated_red_delay_seconds",
    "estimated_red_delay_difference_seconds",
    "estimated_red_delay_difference_percent",
    "fixed_demand_share_error",
    "adaptive_demand_share_error",
    "demand_closer_mode",
    "interpretation",
    "red_delay_assumptions",
    "green_allocation_assumption",
]


def experiment_to_csv_bytes(result: Mapping[str, object]) -> bytes:
    """Export experiment configuration, aggregate metrics, and lane comparisons."""
    base = {
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "junction_id": result["junction_id"],
        "video_identifier": result["video_identifier"],
        "video_name": result["video_name"],
        "frame_count": result["frame_count"],
        "first_frame_index": result["first_frame_index"],
        "last_frame_index": result["last_frame_index"],
        "first_video_timestamp_seconds": result["first_video_timestamp_seconds"],
        "last_video_timestamp_seconds": result["last_video_timestamp_seconds"],
        "first_observed_at_utc": result["first_observed_at_utc"],
        "last_observed_at_utc": result["last_observed_at_utc"],
        "started_at_utc": result["started_at_utc"],
        "completed_at_utc": result["completed_at_utc"],
        "simulation_duration_seconds": result["simulation_duration_seconds"],
        "signal_settings_json": json.dumps(result["signal_settings"], sort_keys=True),
        "detected_vehicle_observation_samples": result[
            "detected_vehicle_observation_samples"
        ],
        "missing_detection_observation_frames": result[
            "missing_detection_observation_frames"
        ],
        "missing_lane_observation_frames": result[
            "missing_lane_observation_frames"
        ],
        "lane_observation_samples_by_lane_json": json.dumps(
            result["lane_observation_samples_by_lane"], sort_keys=True
        ),
        "demand_closer_mode": result["demand_closer_mode"],
        "interpretation": result["interpretation"],
        "red_delay_assumptions": result["red_delay_assumptions"],
        "green_allocation_assumption": result["green_allocation_assumption"],
    }
    records: list[dict[str, object]] = [{"record_type": "configuration", **base}]
    for comparison in result["comparisons"]:
        metric_name = str(comparison["Metric"])
        records.append(
            {
                "record_type": "metric",
                **base,
                "metric": metric_name,
                "fixed_value": comparison["Fixed"],
                "adaptive_value": comparison["Adaptive"],
                "absolute_difference": comparison["Absolute difference"],
                "percentage_difference_from_fixed": comparison[
                    "Percentage difference from fixed (%)"
                ],
            }
        )
    for lane_result in result["lane_results"]:
        records.append(
            {
                "record_type": "lane",
                **base,
                "lane": lane_result["Lane"],
                "lane_data_status": lane_result["Lane data status"],
                "observed_vehicle_count": lane_result[
                    "Detected vehicles (frame detections)"
                ],
                "observed_pcu_demand": lane_result["Observed PCU demand"],
                "lane_observation_samples": lane_result["Lane observation samples"],
                "fixed_observed_vehicle_detections": lane_result[
                    "Fixed observed vehicle detections"
                ],
                "adaptive_observed_vehicle_detections": lane_result[
                    "Adaptive observed vehicle detections"
                ],
                "vehicle_detection_difference": lane_result[
                    "Vehicle detection difference"
                ],
                "vehicle_detection_difference_percent": lane_result[
                    "Vehicle detection difference (%)"
                ],
                "fixed_observed_pcu_demand": lane_result[
                    "Fixed observed PCU demand"
                ],
                "adaptive_observed_pcu_demand": lane_result[
                    "Adaptive observed PCU demand"
                ],
                "pcu_demand_difference": lane_result["PCU demand difference"],
                "pcu_demand_difference_percent": lane_result[
                    "PCU demand difference (%)"
                ],
                "fixed_value": lane_result["Fixed assigned green (s)"],
                "adaptive_value": lane_result["Adaptive assigned green (s)"],
                "absolute_difference": lane_result["Absolute green-time difference (s)"],
                "percentage_difference_from_fixed": lane_result[
                    "Green-time difference (%)"
                ],
                "more_green_allocated": lane_result["More green allocated"],
                "fixed_average_green_seconds": lane_result[
                    "Fixed average green duration (s)"
                ],
                "adaptive_average_green_seconds": lane_result[
                    "Adaptive average green duration (s)"
                ],
                "average_green_duration_difference_seconds": lane_result[
                    "Average green duration difference (s)"
                ],
                "average_green_duration_difference_percent": lane_result[
                    "Average green duration difference (%)"
                ],
                "fixed_green_grants": lane_result["Fixed green grants"],
                "adaptive_green_grants": lane_result["Adaptive green grants"],
                "fixed_estimated_red_delay_seconds": lane_result[
                    "Fixed estimated red delay (s)"
                ],
                "adaptive_estimated_red_delay_seconds": lane_result[
                    "Adaptive estimated red delay (s)"
                ],
                "estimated_red_delay_difference_seconds": lane_result[
                    "Estimated red-delay difference (s)"
                ],
                "estimated_red_delay_difference_percent": lane_result[
                    "Estimated red-delay difference (%)"
                ],
                "fixed_demand_share_error": lane_result["Fixed demand-share error"],
                "adaptive_demand_share_error": lane_result["Adaptive demand-share error"],
            }
        )
    return records_to_csv_bytes(records, EXPERIMENT_CSV_FIELDS)
