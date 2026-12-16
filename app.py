"""Stage 5: Integrated Streamlit Dashboard for the AI Traffic Signal System."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import pandas as pd
import streamlit as st

from src.density_estimator import DensityEstimator
from src.detector import VehicleDetector
from src.congestion_predictor import CongestionPredictor
from src.junction_coordinator import (
    JunctionCoordinator,
    load_junction_configs,
    load_road_connections,
)
from src.lane_counter import LaneCounter
from src.signal_controller import SignalController, SignalSnapshot
from src.traffic_analyzer import (
    FrameTrafficAnalysis,
    TrafficAnalyzer,
    build_lane_table_rows,
    save_analysis_log,
    stream_video_analysis,
)
from src.traffic_analytics import (
    MIN_FORECAST_PAIRS,
    build_junction_summary_rows,
    calculate_forecast_metrics,
    estimate_lane_red_delay,
    records_to_csv_bytes,
    summarize_matched_traffic_samples,
)
from src.utils import load_config

CONFIG_PATH = Path("config/settings.yaml")
SAMPLE_VIDEO_DIR = Path("data/sample_videos")

SIGNAL_BADGE = {
    "GREEN": "🟢 GREEN",
    "YELLOW": "🟡 YELLOW",
    "RED": "🔴 RED",
}


@st.cache_resource
def get_cached_detector(
    model_path: str,
    confidence: float,
    device: str,
    target_classes: tuple[tuple[int, str], ...],
    imgsz: int = 640,
) -> VehicleDetector:
    """Cache YOLOv8n model weights across Streamlit reruns for fast responsiveness."""
    return VehicleDetector(
        model_path=model_path,
        confidence_threshold=confidence,
        device=device,
        target_classes=dict(target_classes),
        imgsz=imgsz,
    )


def discover_sample_videos(video_dir: Path = SAMPLE_VIDEO_DIR) -> list[Path]:
    """List available .mp4 sample clips, prioritizing clean input clips first."""
    if not video_dir.exists():
        return []
    mp4_files = sorted(video_dir.glob("*.mp4"))
    preferred = [
        p
        for p in mp4_files
        if not any(tag in p.stem for tag in ("_annotated", "_stage3", "_stage4"))
    ]
    generated = [p for p in mp4_files if p not in preferred]
    return preferred + generated


def _init_session_state() -> None:
    """Ensure required Streamlit session state keys exist."""
    defaults: dict[str, object] = {
        "running": False,
        "last_frame_rgb": None,
        "last_analysis": None,
        "telemetry_records": [],
        "cycle_history": [],
        "emergency_event_records": [],
        "forecast_evaluation_records": [],
        "analytics_runs": [],
        "latest_junction_observations": {},
        "latest_lane_forecasts": {},
        "traffic_observation_records": [],
        "signal_cycle_records": [],
        "analytics_emergency_events": [],
        "analytics_prediction_records": {},
        "saved_log_path": None,
        "uploaded_temp_path": None,
        "uploaded_file_name": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_kpis(
    kpi_cols: list[object],
    summary_rows: list[dict[str, object]],
    junction_count: int,
) -> None:
    """Render four network KPIs using fresh session samples only."""
    available = [row for row in summary_rows if row["Data status"] == "AVAILABLE"]
    total_vehicles = sum(int(row["Vehicles in sample"]) for row in available)
    total_pcu = sum(float(row["Total PCU"]) for row in available)
    severity_order = ("Low", "Moderate", "High", "Severe")
    levels = [
        str(row["Worst lane congestion"])
        for row in available
        if row["Worst lane congestion"] in severity_order
    ]
    worst_level = max(levels, key=severity_order.index) if levels else "Unavailable"

    kpi_cols[0].metric(
        "Detected vehicles in latest samples",
        total_vehicles if available else "Unavailable",
        f"{len(available)}/{junction_count} junctions reporting",
    )
    kpi_cols[1].metric(
        "Calculated PCU load",
        f"{total_pcu:.1f}" if available else "Unavailable",
        "Calculated from fresh video detections",
    )
    kpi_cols[2].metric(
        "Highest lane congestion",
        worst_level,
        "Among fresh junction samples" if available else "No fresh observations",
    )
    kpi_cols[3].metric(
        "Analytics-healthy / configured",
        f"{len(available)}/{junction_count}",
        "Fresh samples; not field equipment health",
    )


def _render_signal_board(container: object, snap: SignalSnapshot | None) -> None:
    """Render live Red/Yellow/Green status cards for every configured lane."""
    if snap is None:
        container.info("Signal controller not active.")
        return

    with container.container():
        st.caption(
            f"**Mode:** `{snap.mode.upper()}` | **Cycle:** `{snap.cycle_count}` | "
            f"**Reason:** {snap.selection_reason}"
        )
        for lane_name, state in snap.lane_states.items():
            badge = SIGNAL_BADGE.get(state, state)
            waited = snap.skipped_cycles.get(lane_name, 0)
            if lane_name == snap.active_lane and snap.phase in ("GREEN", "YELLOW"):
                detail = f"{snap.remaining_seconds:.1f}s remaining (assigned {snap.assigned_green_seconds:.0f}s)"
            elif snap.phase == "ALL_RED":
                detail = f"Clearance buffer ({snap.remaining_seconds:.1f}s)"
            else:
                detail = f"Waiting ({waited} skipped turns)"
            st.markdown(f"**{lane_name}** — {badge}  \n`{detail}`")


def _render_emergency_status(container: object, analysis: FrameTrafficAnalysis) -> None:
    """Show emergency input provenance without implying visual ambulance detection."""
    lane_text = (
        f" Priority lane: **{analysis.emergency_priority_lane}**."
        if analysis.emergency_priority_lane
        else ""
    )
    if analysis.emergency_status == "DISABLED":
        container.info("Emergency priority is disabled. No ambulance detection is performed.")
    elif analysis.emergency_status == "EXTERNAL INPUT NOT CONNECTED":
        container.info(
            "External emergency input is not connected. No ambulance detection is performed."
        )
    elif analysis.emergency_status == "DEMO ONLY":
        container.warning(f"Demonstration-only emergency input.{lane_text}")
    elif analysis.emergency_status == "DEMO INPUT REJECTED":
        container.warning("Demonstration-only input was rejected; no priority was granted.")
    elif analysis.emergency_status == "INPUT REJECTED":
        container.warning("Emergency input was rejected; no new priority was granted.")
    elif analysis.emergency_status == "TIMED OUT":
        container.warning("Emergency priority timed out; safe signal recovery is in progress.")
    elif analysis.emergency_status == "RECOVERING":
        container.warning(f"Emergency input cleared or lost; safe signal recovery is in progress.{lane_text}")
    elif analysis.emergency_status == "INPUT LOST — RECOVERING":
        container.warning(f"External input lost; safe signal recovery is in progress.{lane_text}")
    elif analysis.emergency_status == "ACTIVE":
        container.success(f"Externally supplied emergency status active.{lane_text}")
    else:
        container.caption("No active emergency input.")


def _render_emergency_events(container: object, records: list[dict[str, object]]) -> None:
    """Display timestamped emergency records retained in this session."""
    if records:
        container.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
    else:
        container.caption("No emergency events recorded.")


def _render_analytics_dashboard(
    cfg: dict[str, object],
    junction_ids: list[str],
    stale_after_seconds: float,
) -> None:
    """Render session-scoped junction, signal, waiting, prediction, and report views."""
    now = datetime.now(timezone.utc)
    latest = st.session_state.latest_junction_observations
    summary_rows = build_junction_summary_rows(
        junction_ids,
        latest,
        now,
        stale_after_seconds,
    )
    available_ids = {
        str(row["Junction"])
        for row in summary_rows
        if row["Data status"] == "AVAILABLE"
    }

    junction_configs = load_junction_configs(cfg)
    prediction_records = st.session_state.analytics_prediction_records
    for junction_id, junction_config in junction_configs.items():
        prediction_cfg = junction_config.prediction
        if not bool(prediction_cfg.get("enabled", True)):
            continue
        database_path = str(prediction_cfg.get("database_path", ":memory:"))
        for record in CongestionPredictor.load_prediction_history(
            database_path,
            junction_id,
            limit=10000,
        ):
            prediction_records[str(record["prediction_id"])] = record

    connections = load_road_connections(cfg, junction_configs)
    coordinator = JunctionCoordinator(junction_configs, connections=connections)
    for junction_id in available_ids:
        observation = latest[junction_id]
        analysis = observation["analysis"]
        coordinator.publish(
            junction_id,
            analysis.lane_densities,
            analysis.lane_forecasts,
            analysis.signal_snapshot,
            timestamp=observation["observed_at"],
        )

    lane_rows: list[dict[str, object]] = []
    signal_rows: list[dict[str, object]] = []
    junction_report_rows: list[dict[str, object]] = []
    connection_rows: list[dict[str, object]] = []
    for summary in summary_rows:
        junction_id = str(summary["Junction"])
        observation = latest.get(junction_id)
        if summary["Data status"] != "AVAILABLE" or observation is None:
            junction_report_rows.append(
                {
                    "junction_id": junction_id,
                    "observed_at": summary["Observed at (UTC)"],
                    "data_status": summary["Data status"],
                    "lane_name": None,
                    "vehicle_count": None,
                    "total_vehicles_sample": None,
                    "pcu": None,
                    "total_pcu_sample": None,
                    "density": None,
                }
            )
            continue

        analysis = observation["analysis"]
        for lane_name, density in analysis.lane_densities.items():
            lane_row = {
                "junction_id": junction_id,
                "observed_at": observation["observed_at"].isoformat(),
                "Lane": lane_name,
                "Vehicles": density.vehicle_count,
                "PCU": density.pcu_score,
                "Density": density.density_level,
                "Signal": (
                    analysis.signal_snapshot.lane_states.get(lane_name, "Unavailable")
                    if analysis.signal_snapshot
                    else "Unavailable"
                ),
            }
            lane_rows.append(lane_row)
            junction_report_rows.append(
                {
                    "junction_id": junction_id,
                    "observed_at": observation["observed_at"].isoformat(),
                    "data_status": "AVAILABLE",
                    "lane_name": lane_name,
                    "vehicle_count": density.vehicle_count,
                    "total_vehicles_sample": analysis.detection_result.total_count,
                    "pcu": density.pcu_score,
                    "total_pcu_sample": round(
                        sum(item.pcu_score for item in analysis.lane_densities.values()),
                        2,
                    ),
                    "density": density.density_level,
                }
            )
            snapshot = analysis.signal_snapshot
            if snapshot is not None:
                signal_rows.append(
                    {
                        "Junction": junction_id,
                        "Lane": lane_name,
                        "Signal state": snapshot.lane_states.get(lane_name, "Unavailable"),
                        "Mode": snapshot.mode.upper(),
                        "Cycle": snapshot.cycle_count,
                        "Assigned green (s)": snapshot.assigned_green_seconds,
                        "Remaining phase (s)": snapshot.remaining_seconds,
                    }
                )

    for connection in connections:
        upstream = latest.get(connection.from_junction)
        downstream = latest.get(connection.to_junction)
        upstream_fresh = connection.from_junction in available_ids
        downstream_fresh = connection.to_junction in available_ids
        upstream_density = (
            upstream["analysis"].lane_densities.get(connection.from_lane)
            if upstream_fresh and upstream is not None
            else None
        )
        downstream_density = (
            downstream["analysis"].lane_densities.get(connection.to_lane)
            if downstream_fresh and downstream is not None
            else None
        )
        coordination = coordinator.coordination_for(
            connection.from_junction,
            as_of=now,
        ).get(connection.from_lane)
        connection_rows.append(
            {
                "Outgoing demand": f"{connection.from_junction} / {connection.from_lane}",
                "Outgoing vehicles": (
                    upstream_density.vehicle_count if upstream_density else "Unavailable"
                ),
                "Outgoing PCU": (
                    upstream_density.pcu_score if upstream_density else "Unavailable"
                ),
                "Incoming demand": f"{connection.to_junction} / {connection.to_lane}",
                "Incoming vehicles": (
                    downstream_density.vehicle_count if downstream_density else "Unavailable"
                ),
                "Incoming PCU": (
                    downstream_density.pcu_score if downstream_density else "Unavailable"
                ),
                "Downstream status": (
                    coordination.downstream_status if coordination else "Unavailable"
                ),
                "Downstream reason": (
                    coordination.reason if coordination else "No configured route"
                ),
            }
        )

    cycle_records = list(st.session_state.signal_cycle_records)
    prediction_records = list(prediction_records.values())
    evaluation_records = [
        record for record in prediction_records if record.get("actual_at") is not None
    ]
    forecast_metrics = calculate_forecast_metrics(evaluation_records)
    waiting_estimates = estimate_lane_red_delay(cycle_records)
    estimate_lookup = {
        (row["Junction"], row["Lane"], row["Mode"]): row
        for row in waiting_estimates
    }
    waiting_rows: list[dict[str, object]] = []
    waiting_junction_rows: list[dict[str, object]] = []
    for junction_id, junction_config in junction_configs.items():
        for lane_name in junction_config.lanes:
            for mode in ("ADAPTIVE", "FIXED"):
                estimate = estimate_lookup.get((junction_id, lane_name, mode))
                waiting_rows.append(
                    estimate
                    or {
                        "Junction": junction_id,
                        "Lane": lane_name,
                        "Mode": mode,
                        "Estimate status": "UNAVAILABLE",
                        "Mean red-delay estimate (s)": None,
                        "Completed intervals": 0,
                    }
                )
        for mode in ("ADAPTIVE", "FIXED"):
            lane_estimates = [
                estimate_lookup[(junction_id, lane_name, mode)]
                for lane_name in junction_config.lanes
                if (junction_id, lane_name, mode) in estimate_lookup
            ]
            waiting_junction_rows.append(
                {
                    "Junction": junction_id,
                    "Mode": mode,
                    "Estimate status": "ESTIMATED" if lane_estimates else "UNAVAILABLE",
                    "Unweighted mean red-delay estimate (s)": (
                        round(
                            sum(
                                float(row["Mean red-delay estimate (s)"])
                                for row in lane_estimates
                            )
                            / len(lane_estimates),
                            2,
                        )
                        if lane_estimates
                        else None
                    ),
                    "Lanes represented": len(lane_estimates),
                }
            )

    mode_rows: list[dict[str, object]] = []
    for mode in ("adaptive", "fixed"):
        records = [record for record in cycle_records if record["mode"] == mode]
        if records:
            mode_rows.append(
                {
                    "Mode": mode.upper(),
                    "Recorded green starts": len(records),
                    "Simulation runs": len({record["run_id"] for record in records}),
                    "Mean assigned green (s)": round(
                        sum(float(record["duration_seconds"]) for record in records)
                        / len(records),
                        2,
                    ),
                    "Mean active-lane PCU": round(
                        sum(float(record["lane_pcu"]) for record in records)
                        / len(records),
                        2,
                    ),
                }
            )
        else:
            mode_rows.append(
                {
                    "Mode": mode.upper(),
                    "Recorded green starts": "Unavailable",
                    "Simulation runs": 0,
                    "Mean assigned green (s)": None,
                    "Mean active-lane PCU": None,
                }
            )
    matched_mode_rows = summarize_matched_traffic_samples(
        st.session_state.traffic_observation_records
    )
    matched_samples = int(matched_mode_rows[0]["Matched samples"])

    st.divider()
    st.header("Traffic analytics")
    st.caption(
        "Measured traffic observations, calculated estimates, and congestion predictions are "
        "identified separately below. Signal control is simulated; this dashboard does not "
        "control physical traffic lights. Freshness describes video samples, not equipment health."
    )
    st.caption(
        "Latest observations, signal-cycle history, emergency events, and mode comparisons are "
        "session-only and reset with a new session or process. Prediction history is stored in "
        "the configured SQLite database; the per-run telemetry CSV is also saved under `data/logs`."
    )
    overview_tab, junction_tab, signal_tab, waiting_tab, forecast_tab, emergency_tab = st.tabs(
        [
            "Overview",
            "Junctions & coordination",
            "Signal performance",
            "Waiting-time estimates",
            "Congestion predictions",
            "Emergency & reports",
        ]
    )

    with overview_tab:
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
        st.caption(
            f"Freshness threshold: {stale_after_seconds:g} seconds. "
            "Vehicle counts are video-derived detections; PCU and congestion are calculated "
            "from those detections. Totals use one latest fresh sample per junction; stale or "
            "missing observations are unavailable, never treated as zero."
        )
        current_signals = [
            row for row in signal_rows if row["Signal state"] != "Unavailable"
        ]
        if current_signals:
            st.subheader("Active signal states")
            st.dataframe(
                pd.DataFrame(current_signals),
                width="stretch",
                hide_index=True,
            )

    with junction_tab:
        st.subheader("Junction comparison")
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
        st.subheader(        "Measured lane demand (video observations)")
        if lane_rows:
            lane_df = pd.DataFrame(lane_rows)
            st.bar_chart(lane_df.pivot_table(
                index="Lane", columns="junction_id", values="PCU", aggfunc="first"
            ))
            st.dataframe(lane_df, width="stretch", hide_index=True)
        else:
            st.info("No fresh lane observations are available.")
        st.subheader("Configured incoming/outgoing demand links")
        if connection_rows:
            st.dataframe(
                pd.DataFrame(connection_rows),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No road connections are configured.")

    with signal_tab:
        st.subheader("Fixed-time and adaptive operation")
        st.caption(
            "Measured traffic on matched inputs (same junction, clip, frame, and lane). "
            "PCU is calculated from detected vehicles and is traffic context, not a "
            "signal-control outcome."
        )
        st.dataframe(
            pd.DataFrame(matched_mode_rows),
            width="stretch",
            hide_index=True,
        )
        st.dataframe(pd.DataFrame(mode_rows), width="stretch", hide_index=True)
        st.caption(
            f"Comparable traffic samples: {matched_samples} same-junction, same-clip, "
            "same-frame lane observations present in both modes. Mode results are "
            "otherwise separate simulation runs; no percentage improvement is inferred."
        )
        if cycle_records:
            st.subheader("Signal cycle history")
            cycle_df = pd.DataFrame(cycle_records)
            cycle_df["Run / junction / cycle"] = cycle_df.apply(
                lambda row: (
                    f"{str(row['run_id'])[:8]} / {row['junction_id']} / "
                    f"{row['Cycle']}"
                ),
                axis=1,
            )
            st.bar_chart(
                cycle_df.pivot_table(
                    index="Run / junction / cycle",
                    columns="mode",
                    values="duration_seconds",
                    aggfunc="first",
                )
            )
            st.dataframe(cycle_df, width="stretch", hide_index=True)
        else:
            st.info("No signal cycle history is available.")
        if signal_rows:
            st.subheader("Latest lane allocation")
            st.dataframe(pd.DataFrame(signal_rows), width="stretch", hide_index=True)

    with waiting_tab:
        st.subheader("Schedule-based mean red-delay estimate")
        st.warning(
            "This is an estimate, not measured vehicle waiting time. It uses complete "
            "same-run intervals between green starts and assumes arrivals are uniformly "
            "distributed throughout the signal cycle. It excludes queues, vehicle "
            "trajectories, and non-signal delay."
        )
        st.dataframe(pd.DataFrame(waiting_rows), width="stretch", hide_index=True)
        st.subheader("Junction-level estimate")
        st.dataframe(
            pd.DataFrame(waiting_junction_rows),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Junction values are unweighted means of available lane estimates; they are "
            "not traffic-volume-weighted or measured waiting times."
        )
        if not waiting_estimates:
            st.info(
                "Unavailable until at least two green starts for the same lane are "
                "recorded in one run."
            )

    with forecast_tab:
        st.subheader("Issued congestion predictions")
        st.caption(
            "Predicted PCU is a forecast; actual PCU is a subsequent measured video "
            "observation. Forecast history is stored in SQLite at the configured path; "
            "records from an in-memory database cannot be reloaded across runs or sessions."
        )
        st.write(
            f"Paired observations: {forecast_metrics['paired_observations']} "
            f"(minimum {MIN_FORECAST_PAIRS} for evaluation metrics)"
        )
        st.caption(
            "MAE and RMSE summarize completed predicted-PCU versus later observed-PCU pairs "
            "across the available junction records; they are not percentage improvements."
        )
        if forecast_metrics["mae_pcu"] is not None:
            st.write(
                f"MAE: {forecast_metrics['mae_pcu']} PCU · "
                f"RMSE: {forecast_metrics['rmse_pcu']} PCU"
            )
        else:
            st.info("Insufficient paired observations; MAE and RMSE are unavailable.")
        if prediction_records:
            prediction_df = pd.DataFrame(prediction_records).sort_values(
                "issued_at", ascending=False
            )
            st.dataframe(prediction_df, width="stretch", hide_index=True)
        else:
            st.info("No issued predictions have been recorded.")
        st.subheader("Latest forecast availability")
        latest_forecasts = st.session_state.latest_lane_forecasts
        summary_status = {
            str(row["Junction"]): str(row["Data status"]) for row in summary_rows
        }
        forecast_rows = []
        for junction_id, junction_config in junction_configs.items():
            forecasts = latest_forecasts.get(junction_id, {})
            data_status = summary_status[junction_id]
            for lane_name in junction_config.lanes:
                forecast = forecasts.get(lane_name)
                forecast_rows.append(
                    {
                        "junction_id": junction_id,
                        "lane_name": lane_name,
                        "data_status": data_status,
                        "forecast_status": (
                            forecast["status"]
                            if forecast and data_status == "AVAILABLE"
                            else "UNAVAILABLE"
                            if data_status == "AVAILABLE"
                            else data_status
                        ),
                        "issued_at": forecast["issued_at"] if forecast else None,
                        "target_at": forecast["target_at"] if forecast else None,
                        "horizon_seconds": (
                            forecast["horizon_seconds"] if forecast else None
                        ),
                        "predicted_pcu": (
                            forecast["predicted_pcu"]
                            if forecast and data_status == "AVAILABLE"
                            else None
                        ),
                        "method": forecast["method"] if forecast else None,
                    }
                )
        st.dataframe(pd.DataFrame(forecast_rows), width="stretch", hide_index=True)

    with emergency_tab:
        st.subheader("Emergency event history")
        st.caption(
            "Events originate from externally supplied or demonstration inputs. "
            "No ambulance recognition is performed."
        )
        emergency_records = list(st.session_state.analytics_emergency_events)
        if emergency_records:
            st.dataframe(
                pd.DataFrame(emergency_records),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No emergency events recorded in this session.")

        st.subheader("CSV reports")
        report_columns = {
            "Junction statistics": (
                junction_report_rows,
                [
                    "junction_id",
                    "observed_at",
                    "data_status",
                    "lane_name",
                    "vehicle_count",
                    "total_vehicles_sample",
                    "pcu",
                    "total_pcu_sample",
                    "density",
                ],
                "junction_traffic_statistics.csv",
            ),
            "Signal cycle history": (
                cycle_records,
                [
                    "run_id",
                    "junction_id",
                    "timestamp",
                    "simulation_elapsed_seconds",
                    "mode",
                    "Cycle",
                    "Green Lane",
                    "duration_seconds",
                    "Duration (s)",
                    "lane_pcu",
                    "Reason",
                    "source_name",
                    "source_key",
                    "frame_index",
                ],
                "signal_cycle_history.csv",
            ),
            "Prediction evaluations": (
                evaluation_records,
                [
                    "prediction_id",
                    "junction_id",
                    "lane_name",
                    "issued_at",
                    "target_at",
                    "actual_at",
                    "horizon_seconds",
                    "actual_elapsed_seconds",
                    "predicted_pcu",
                    "actual_pcu",
                    "predicted_density_level",
                    "actual_density_level",
                    "method",
                    "observation_status",
                ],
                "congestion_prediction_evaluations.csv",
            ),
            "Emergency event history": (
                emergency_records,
                [
                    "timestamp",
                    "junction_id",
                    "emergency_status",
                    "priority_lane",
                    "signal_action",
                    "source",
                    "run_id",
                ],
                "emergency_event_history.csv",
            ),
        }
        download_cols = st.columns(2)
        for index, (label, (records, fieldnames, filename)) in enumerate(
            report_columns.items()
        ):
            download_cols[index % 2].download_button(
                f"Download {label} CSV",
                data=records_to_csv_bytes(records, fieldnames),
                file_name=filename,
                mime="text/csv",
            )


def _build_analyzer_from_sidebar(
    cfg: dict[str, object],
    confidence: float,
    imgsz: int,
    signal_mode: str,
    min_green: int,
    max_green: int,
    seconds_per_pcu: float,
    emergency_cfg: dict[str, object],
    junction_id: str | None = None,
) -> TrafficAnalyzer:
    """Wire Stage 2 detector, Stage 3 lane/density, and Stage 4 signal controller."""
    selected_junction_cfg: dict[str, object] = cfg
    if junction_id is not None:
        junctions = cfg.get("junctions")
        if isinstance(junctions, dict) and junction_id in junctions:
            selected_junction_cfg = dict(junctions[junction_id])
            selected_junction_cfg["pcu_weights"] = cfg.get("pcu_weights")
            selected_junction_cfg["density_thresholds"] = cfg.get("density_thresholds")

    det_cfg = cfg.get("detector", {})
    raw_targets = det_cfg.get("target_classes", {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"})
    target_tuple = tuple((int(k), str(v)) for k, v in raw_targets.items())

    detector = get_cached_detector(
        model_path=str(det_cfg.get("model_path", "models/yolov8n.pt")),
        confidence=float(confidence),
        device=str(det_cfg.get("device", "cpu")),
        target_classes=target_tuple,
        imgsz=int(imgsz),
    )
    lane_counter = LaneCounter(
        lanes=(
            selected_junction_cfg.get("lanes", cfg.get("lanes", {}))
            if isinstance(selected_junction_cfg, dict)
            else cfg.get("lanes", {})
        ),
        vehicle_classes=[str(v) for _, v in target_tuple],
    )
    density_estimator = DensityEstimator(
        pcu_weights=cfg.get("pcu_weights"),
        thresholds=cfg.get("density_thresholds"),
    )
    sig_cfg = (
        selected_junction_cfg.get("signal", cfg.get("signal", {}))
        if isinstance(selected_junction_cfg, dict)
        else cfg.get("signal", {})
    )
    emergency_cfg = (
        selected_junction_cfg.get("emergency", emergency_cfg)
        if isinstance(selected_junction_cfg, dict)
        else emergency_cfg
    )
    signal_controller = SignalController(
        lane_names=list(lane_counter.lanes.keys()),
        min_green_seconds=min_green,
        max_green_seconds=max_green,
        base_green_seconds=min_green,
        seconds_per_pcu=seconds_per_pcu,
        yellow_seconds=sig_cfg.get("yellow_seconds", 3),
        all_red_seconds=sig_cfg.get("all_red_seconds", 1),
        fixed_timer_seconds=sig_cfg.get("fixed_timer_seconds", 30),
        mode=signal_mode,
        emergency_timeout_seconds=emergency_cfg.get("timeout_seconds", 120),
        emergency_recovery_seconds=emergency_cfg.get("recovery_green_seconds", 5),
        emergency_input_max_age_seconds=emergency_cfg.get("input_max_age_seconds", 5),
        junction_id=(
            junction_id
            or str(emergency_cfg.get("junction_id", "JUNCTION-1"))
        ),
    )
    prediction_cfg = (
        selected_junction_cfg.get("prediction", cfg.get("prediction", {}))
        if isinstance(selected_junction_cfg, dict)
        else cfg.get("prediction", {})
    )
    congestion_predictor = None
    if bool(prediction_cfg.get("enabled", True)):
        congestion_predictor = CongestionPredictor(
            density_estimator=density_estimator,
            junction_id=(
                junction_id
                or str(
                    prediction_cfg.get(
                        "junction_id",
                        emergency_cfg.get("junction_id", "JUNCTION-1"),
                    )
                )
            ),
            history_window_seconds=float(prediction_cfg.get("history_window_seconds", 1800)),
            forecast_horizon_seconds=float(prediction_cfg.get("forecast_horizon_seconds", 300)),
            minimum_observations=int(prediction_cfg.get("minimum_observations", 3)),
            smoothing_window_observations=int(prediction_cfg.get("smoothing_window_observations", 3)),
            prediction_interval_seconds=float(prediction_cfg.get("prediction_interval_seconds", 30)),
            database_path=str(prediction_cfg.get("database_path", ":memory:")),
        )
    return TrafficAnalyzer(
        detector=detector,
        lane_counter=lane_counter,
        density_estimator=density_estimator,
        signal_controller=signal_controller,
        emergency_enabled=bool(emergency_cfg.get("enabled", False)),
        congestion_predictor=congestion_predictor,
        junction_id=junction_id or str(emergency_cfg.get("junction_id", "JUNCTION-1")),
    )


def main() -> None:
    """Run the Streamlit AI Automated Traffic Signal dashboard."""
    st.set_page_config(
        page_title="AI Automated Traffic Signal System",
        page_icon="🚦",
        layout="wide",
    )
    _init_session_state()

    cfg = load_config(CONFIG_PATH)
    video_cfg = cfg.get("video", {})
    det_cfg = cfg.get("detector", {})
    sig_cfg = cfg.get("signal", {})
    emergency_cfg = cfg.get("emergency", {})
    dashboard_cfg = cfg.get("dashboard", {})
    stale_after_seconds = float(dashboard_cfg.get("stale_after_seconds", 300))
    junction_configs = cfg.get("junctions")
    available_junction_ids = (
        list(junction_configs.keys())
        if isinstance(junction_configs, dict) and junction_configs
        else [str(emergency_cfg.get("junction_id", "JUNCTION-1"))]
    )

    st.title("🚦 AI Automated Traffic Signal Management System")
    st.caption(
        "Video-sampled YOLOv8n vehicle detection, Indian PCU lane density estimation, "
        "and simulated signal control. This dashboard does not control physical signals. "
        "Emergency priority requires an external validated input; no ambulance recognition "
        "is performed."
    )

    # ---- Sidebar Configuration ----
    with st.sidebar:
        st.header("Video & System Controls")
        selected_junction_id = st.selectbox(
            "Assign video to junction",
            options=available_junction_ids,
            index=0,
            help="Only this junction receives observations from the selected video.",
        )
        source_choice = st.radio(
            "Video Input Source",
            options=["Sample Video (.mp4)", "Upload Traffic Video (.mp4)"],
            index=0,
        )

        selected_video_path: Path | None = None
        if source_choice == "Sample Video (.mp4)":
            samples = discover_sample_videos()
            if samples:
                chosen_sample = st.selectbox(
                    "Choose Sample Video",
                    options=samples,
                    format_func=lambda p: p.name,
                )
                selected_video_path = chosen_sample
            else:
                st.warning("No .mp4 files found in data/sample_videos/. Please upload one.")
        else:
            uploaded = st.file_uploader("Upload an .mp4 traffic clip", type=["mp4"])
            if uploaded is not None:
                if (
                    st.session_state.uploaded_file_name != uploaded.name
                    or st.session_state.uploaded_temp_path is None
                    or not Path(str(st.session_state.uploaded_temp_path)).exists()
                ):
                    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                    tmp_file.write(uploaded.read())
                    tmp_file.close()
                    st.session_state.uploaded_temp_path = tmp_file.name
                    st.session_state.uploaded_file_name = uploaded.name
                selected_video_path = Path(str(st.session_state.uploaded_temp_path))

        st.divider()
        st.subheader("AI & Signal Parameters")
        signal_mode = st.selectbox(
            "Signal Control Mode",
            options=["adaptive", "fixed"],
            format_func=lambda m: "AI Adaptive (PCU Density)" if m == "adaptive" else "Fixed Timer (Baseline)",
        )
        confidence = st.slider(
            "YOLO Confidence Threshold",
            min_value=0.15,
            max_value=0.75,
            value=float(det_cfg.get("confidence_threshold", 0.35)),
            step=0.05,
        )
        imgsz = st.selectbox(
            "YOLO Inference Size",
            options=[640, 480],
            index=0 if int(det_cfg.get("imgsz", 640)) == 640 else 1,
            format_func=lambda s: f"{s}px ({'Higher Accuracy' if s == 640 else 'Faster CPU FPS'})",
        )
        frame_skip = st.slider(
            "Frame Skip (CPU Speedup)",
            min_value=1,
            max_value=6,
            value=int(video_cfg.get("frame_skip", 2)),
            step=1,
        )
        min_green = st.slider(
            "Min Green (seconds)",
            min_value=5,
            max_value=30,
            value=int(sig_cfg.get("min_green_seconds", 10)),
            step=1,
        )
        max_green = st.slider(
            "Max Green (seconds)",
            min_value=max(min_green, 20),
            max_value=90,
            value=max(min_green, int(sig_cfg.get("max_green_seconds", 60))),
            step=5,
        )
        seconds_per_pcu = st.slider(
            "Seconds Added per PCU",
            min_value=0.5,
            max_value=4.0,
            value=float(sig_cfg.get("seconds_per_pcu", 1.8)),
            step=0.1,
        )
        time_scale = st.slider(
            "Simulation Speed Multiplier",
            min_value=1.0,
            max_value=15.0,
            value=6.0,
            step=1.0,
            help="1.0 = real-time video speed; higher values speed up signal cycle transitions on short clips.",
        )
        max_frames_limit = st.number_input(
            "Max Frames to Process (0 = full video)",
            min_value=0,
            max_value=5000,
            value=120,
            step=30,
        )

    # ---- Action Bar ----
    btn_col1, btn_col2, _ = st.columns([1.2, 1.0, 3.8])
    start_clicked = btn_col1.button(
        "▶ Start Simulation",
        type="primary",
        disabled=selected_video_path is None,
        width="stretch",
    )
    stop_clicked = btn_col2.button("⏹ Stop", width="stretch")

    if stop_clicked:
        st.session_state.running = False
    if start_clicked and selected_video_path is not None:
        st.session_state.running = True
        st.session_state.telemetry_records = []
        st.session_state.cycle_history = []
        st.session_state.emergency_event_records = []
        st.session_state.saved_log_path = None
        run_id = uuid4().hex
        st.session_state.current_run_id = run_id
        st.session_state.analytics_runs.append(
            {
                "run_id": run_id,
                "junction_id": selected_junction_id,
                "mode": signal_mode,
                "source_key": str(selected_video_path.resolve()),
                "source_name": selected_video_path.name,
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    # ---- Placeholders for Live Updates ----
    kpi_cols = st.columns(4)
    kpi_slots = [col.empty() for col in kpi_cols]
    initial_summary_rows = build_junction_summary_rows(
        available_junction_ids,
        st.session_state.latest_junction_observations,
        datetime.now(timezone.utc),
        stale_after_seconds,
    )
    _render_kpis(kpi_slots, initial_summary_rows, len(available_junction_ids))

    left_col, right_col = st.columns([1.65, 1.0])
    with left_col:
        st.subheader("Video Simulation & Lane Feed")
        video_slot = st.empty()
    with right_col:
        st.subheader("Traffic Signal Status")
        signal_slot = st.empty()
        st.subheader("Emergency Corridor")
        emergency_status_slot = st.empty()
        st.subheader("Lane-Wise Density Breakdown")
        table_slot = st.empty()

    st.divider()
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Latest Lane PCU Load")
        pcu_chart_slot = st.empty()
    with chart_col2:
        st.subheader("Signal Phase History & Telemetry")
        history_slot = st.empty()
        st.subheader("Emergency Event Log")
        emergency_events_slot = st.empty()

    # ---- Live Execution Loop ----
    if st.session_state.running and selected_video_path is not None:
        analyzer = _build_analyzer_from_sidebar(
            cfg=cfg,
            confidence=confidence,
            imgsz=imgsz,
            signal_mode=signal_mode,
            min_green=min_green,
            max_green=max_green,
            seconds_per_pcu=seconds_per_pcu,
            emergency_cfg=emergency_cfg,
            junction_id=selected_junction_id,
        )
        resize_width = int(video_cfg.get("resize_width", 960))
        effective_max_frames = int(max_frames_limit) if max_frames_limit > 0 else None
        last_recorded_cycle = -1
        simulation_elapsed_seconds = 0.0
        run_id = str(st.session_state.get("current_run_id", uuid4().hex))
        source_key = str(selected_video_path.resolve())

        for event in stream_video_analysis(
            video_path=selected_video_path,
            analyzer=analyzer,
            resize_width=resize_width,
            frame_skip=frame_skip,
            max_frames=effective_max_frames,
            signal_time_scale=time_scale,
        ):
            if not st.session_state.running:
                break

            analysis = event.analysis
            observed_at = event.observed_at or datetime.now(timezone.utc)
            simulation_elapsed_seconds += event.elapsed_seconds
            analysis_junction_id = analysis.junction_id or selected_junction_id
            if analysis_junction_id != selected_junction_id:
                raise RuntimeError(
                    "Analysis junction ID does not match the junction selected for this video."
                )
            if any(
                forecast.junction_id != analysis_junction_id
                for forecast in analysis.lane_forecasts.values()
            ) or any(
                evaluation.junction_id != analysis_junction_id
                for evaluation in analysis.forecast_evaluations
            ):
                raise RuntimeError("Prediction records were produced for a different junction.")
            if any(
                emergency_event.junction_id != analysis_junction_id
                for emergency_event in analysis.emergency_events
            ):
                raise RuntimeError("Emergency records were produced for a different junction.")
            frame_rgb = cv2.cvtColor(event.annotated_frame, cv2.COLOR_BGR2RGB)
            st.session_state.last_frame_rgb = frame_rgb
            st.session_state.last_analysis = analysis
            lane_metrics = [
                {
                    "Lane": lane_name,
                    "Vehicles": density.vehicle_count,
                    "PCU": density.pcu_score,
                    "Density": density.density_level,
                    "Counts by class": dict(density.counts_by_class),
                }
                for lane_name, density in analysis.lane_densities.items()
            ]
            st.session_state.latest_junction_observations[analysis_junction_id] = {
                "observed_at": observed_at,
                "vehicle_count": analysis.detection_result.total_count,
                "lane_metrics": lane_metrics,
                "signal": (
                    {
                        "phase": analysis.signal_snapshot.phase,
                        "active_lane": analysis.signal_snapshot.active_lane,
                        "mode": analysis.signal_snapshot.mode,
                    }
                    if analysis.signal_snapshot
                    else None
                ),
                "analysis": analysis,
                "run_id": run_id,
                "source_name": selected_video_path.name,
                "source_key": source_key,
            }
            st.session_state.latest_lane_forecasts[analysis_junction_id] = {}
            for lane_name, density in analysis.lane_densities.items():
                st.session_state.traffic_observation_records.append(
                    {
                        "run_id": run_id,
                        "junction_id": analysis_junction_id,
                        "source_name": selected_video_path.name,
                        "source_key": source_key,
                        "frame_index": event.frame_index,
                        "timestamp": observed_at.isoformat(),
                        "mode": signal_mode,
                        "lane_name": lane_name,
                        "vehicle_count": density.vehicle_count,
                        "pcu": density.pcu_score,
                    }
                )

            snap = analysis.signal_snapshot
            if snap is not None and snap.phase == "GREEN" and snap.cycle_count > last_recorded_cycle:
                last_recorded_cycle = snap.cycle_count
                cycle_record = {
                    "run_id": run_id,
                    "junction_id": analysis_junction_id,
                    "timestamp": observed_at.isoformat(),
                    "simulation_elapsed_seconds": round(simulation_elapsed_seconds, 3),
                    "mode": snap.mode,
                    "Cycle": snap.cycle_count,
                    "Green Lane": snap.active_lane,
                    "duration_seconds": snap.assigned_green_seconds,
                    "Duration (s)": snap.assigned_green_seconds,
                    "lane_pcu": (
                        analysis.lane_densities[snap.active_lane].pcu_score
                        if snap.active_lane in analysis.lane_densities
                        else 0.0
                    ),
                    "Reason": snap.selection_reason,
                    "source_name": selected_video_path.name,
                    "source_key": source_key,
                    "frame_index": event.frame_index,
                }
                st.session_state.cycle_history.append(cycle_record)
                st.session_state.signal_cycle_records.append(cycle_record)

            telemetry_row: dict[str, object] = {
                "frame": event.frame_index,
                "timestamp": observed_at.isoformat(),
                "run_id": run_id,
                "mode": signal_mode,
                "junction_id": analysis_junction_id,
                "processing_fps": event.processing_fps,
                "total_vehicles": analysis.detection_result.total_count,
                "active_lane": snap.active_lane if snap else "N/A",
                "signal_phase": snap.phase if snap else "N/A",
                "remaining_seconds": snap.remaining_seconds if snap else 0.0,
            }
            for lane_name, density in analysis.lane_densities.items():
                telemetry_row[f"{lane_name}_pcu"] = density.pcu_score
                telemetry_row[f"{lane_name}_veh"] = density.vehicle_count
            telemetry_row["emergency_status"] = analysis.emergency_status
            telemetry_row["emergency_source"] = analysis.emergency_source
            telemetry_row["emergency_priority_lane"] = analysis.emergency_priority_lane
            telemetry_row["emergency_signal_actions"] = " | ".join(
                event.signal_action for event in (analysis.emergency_events or [])
            )
            telemetry_row["emergency_events"] = json.dumps(
                [event.to_record() for event in (analysis.emergency_events or [])]
            )
            for lane_name, forecast in analysis.lane_forecasts.items():
                telemetry_row[f"{lane_name}_forecast_status"] = forecast.status
                telemetry_row[f"{lane_name}_predicted_pcu"] = forecast.predicted_pcu
                telemetry_row[f"{lane_name}_forecast_horizon_s"] = forecast.horizon_seconds
                telemetry_row[f"{lane_name}_forecast_target_at"] = forecast.target_at.isoformat()
                st.session_state.latest_lane_forecasts.setdefault(
                    analysis_junction_id, {}
                )[lane_name] = {
                    "lane_name": lane_name,
                    "status": forecast.status,
                    "issued_at": forecast.issued_at.isoformat(),
                    "target_at": forecast.target_at.isoformat(),
                    "horizon_seconds": forecast.horizon_seconds,
                    "predicted_pcu": forecast.predicted_pcu,
                    "predicted_density_level": forecast.predicted_density_level,
                    "observations_used": forecast.observations_used,
                    "method": forecast.method,
                }
            st.session_state.telemetry_records.append(telemetry_row)
            for event_record in (item.to_record() for item in (analysis.emergency_events or [])):
                st.session_state.emergency_event_records.append(event_record)
                st.session_state.analytics_emergency_events.append(
                    {**event_record, "run_id": run_id}
                )
            st.session_state.forecast_evaluation_records.extend(
                evaluation.to_record() for evaluation in analysis.forecast_evaluations
            )
            for evaluation in analysis.forecast_evaluations:
                record = evaluation.to_record()
                st.session_state.analytics_prediction_records[
                    str(record["prediction_id"])
                ] = {**record, "observation_status": "observed"}

            # Update UI placeholders
            summary_rows = build_junction_summary_rows(
                available_junction_ids,
                st.session_state.latest_junction_observations,
                observed_at,
                stale_after_seconds,
            )
            _render_kpis(kpi_slots, summary_rows, len(available_junction_ids))
            video_slot.image(
                frame_rgb,
                caption=f"Frame {event.frame_index} • Pipeline Speed: {event.processing_fps:.1f} FPS",
                width="stretch",
            )
            _render_signal_board(signal_slot, snap)
            _render_emergency_status(emergency_status_slot, analysis)
            _render_emergency_events(
                emergency_events_slot, st.session_state.emergency_event_records
            )

            lane_rows = build_lane_table_rows(analysis)
            lane_df = pd.DataFrame(lane_rows)
            table_slot.dataframe(lane_df, width="stretch", hide_index=True)

            pcu_chart_slot.bar_chart(lane_df.set_index("Lane")[["PCU Load", "Vehicles"]])
            if st.session_state.cycle_history:
                history_slot.dataframe(
                    pd.DataFrame(st.session_state.cycle_history),
                    width="stretch",
                    hide_index=True,
                )

        st.session_state.running = False
        if analyzer.congestion_predictor is not None:
            try:
                for record in analyzer.congestion_predictor.prediction_history(limit=10000):
                    prediction_id = str(record["prediction_id"])
                    st.session_state.analytics_prediction_records[prediction_id] = record
            finally:
                analyzer.congestion_predictor.close()
        if st.session_state.telemetry_records:
            st.session_state.saved_log_path = str(
                save_analysis_log(st.session_state.telemetry_records)
            )
            st.success(
                f"Simulation complete ({len(st.session_state.telemetry_records)} processed frames). "
                f"Log saved to `{st.session_state.saved_log_path}`."
            )

    # ---- Idle / Post-Run Display ----
    elif st.session_state.last_analysis is not None and st.session_state.last_frame_rgb is not None:
        analysis = st.session_state.last_analysis
        summary_rows = build_junction_summary_rows(
            available_junction_ids,
            st.session_state.latest_junction_observations,
            datetime.now(timezone.utc),
            stale_after_seconds,
        )
        _render_kpis(kpi_slots, summary_rows, len(available_junction_ids))
        video_slot.image(st.session_state.last_frame_rgb, width="stretch")
        _render_signal_board(signal_slot, analysis.signal_snapshot)
        _render_emergency_status(emergency_status_slot, analysis)
        _render_emergency_events(
            emergency_events_slot, st.session_state.emergency_event_records
        )

        lane_df = pd.DataFrame(build_lane_table_rows(analysis))
        table_slot.dataframe(lane_df, width="stretch", hide_index=True)
        pcu_chart_slot.bar_chart(lane_df.set_index("Lane")[["PCU Load", "Vehicles"]])

        if st.session_state.cycle_history:
            history_slot.dataframe(
                pd.DataFrame(st.session_state.cycle_history),
                width="stretch",
                hide_index=True,
            )
        if st.session_state.telemetry_records:
            csv_bytes = pd.DataFrame(st.session_state.telemetry_records).to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download Telemetry CSV",
                data=csv_bytes,
                file_name="traffic_signal_telemetry.csv",
                mime="text/csv",
            )
    else:
        video_slot.info(
            "Select a sample `.mp4` or upload a traffic video in the sidebar, then click **▶ Start Simulation**."
        )
        signal_slot.info("Signal statuses for all lanes will appear here during simulation.")
        table_slot.info("Per-lane vehicle counts and PCU scores will appear here.")

    _render_analytics_dashboard(
        cfg=cfg,
        junction_ids=available_junction_ids,
        stale_after_seconds=stale_after_seconds,
    )


if __name__ == "__main__":
    main()
