"""Stage 5: Integrated Streamlit Dashboard for the AI Traffic Signal System."""
from __future__ import annotations

import html
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4

import cv2
import pandas as pd
import streamlit as st

from src.ambulance_detector import AmbulanceDetector, AmbulanceFrameStatus
from src.density_estimator import DensityEstimator
from src.detector import VehicleDetector
from src.congestion_predictor import CongestionPredictor
from src.emergency_detection import EmergencySignal
from src.junction_coordinator import (
    EmergencyArrivalUpdate,
    EmergencyRoute,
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
    observation_status,
    calculate_forecast_metrics,
    estimate_lane_red_delay,
    records_to_csv_bytes,
    summarize_matched_traffic_samples,
)
from src.traffic_experiment import (
    TrafficObservation,
    experiment_to_csv_bytes,
    identify_video,
    run_fixed_adaptive_experiment,
)
from src.utils import load_config

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
SAMPLE_VIDEO_DIR = PROJECT_ROOT / "data" / "sample_videos"

SIGNAL_BADGE = {
    "GREEN": "🟢 GREEN",
    "YELLOW": "🟡 YELLOW",
    "RED": "🔴 RED",
}
SIGNAL_DIRECTIONS = ("North", "East", "South", "West")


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


@st.cache_resource
def get_cached_ambulance_detector(
    model_path: str,
    confidence: float,
    confirmation_frames: int,
    stale_frames: int,
    device: str,
    iou_threshold: float,
) -> AmbulanceDetector:
    """Cache only the configured custom-class ambulance model; never download a fallback."""
    return AmbulanceDetector(
        model_path=model_path,
        confidence_threshold=confidence,
        confirmation_frames=confirmation_frames,
        stale_frames=stale_frames,
        device=device,
        iou_threshold=iou_threshold,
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
        "ambulance_event_records": [],
        "last_ambulance_event_key": None,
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
        "fixed_adaptive_experiment": None,
        "fixed_adaptive_experiment_status": "NOT STARTED",
        "fixed_adaptive_experiment_error": None,
        "green_corridor_route": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


class _GreenCorridorProvider:
    """Supply the existing controller with a dashboard-confirmed corridor input."""

    def __init__(
        self,
        route_id: str,
        junction_id: str,
        lane_name: str,
        source: str,
    ) -> None:
        if source not in ("demo", "ai_ambulance_detection"):
            raise ValueError("Green corridor provider supports demo or confirmed AI routes only.")
        self.route_id = route_id
        self.junction_id = junction_id
        self.lane_name = lane_name
        self.source = source

    def get_signal(self) -> EmergencySignal:
        return EmergencySignal(
            active=True,
            lane_name=self.lane_name,
            source=self.source,
            timestamp=datetime.now(timezone.utc),
            route_id=self.route_id,
            junction_id=self.junction_id,
        )


def _green_corridor_route_dict(
    status: object,
    route: EmergencyRoute,
) -> dict[str, object]:
    """Create the session-safe representation of an existing route status."""
    return {
        "route_id": status.route_id,
        "status": status.status,
        "current_junction_id": status.current_junction_id,
        "current_lane": status.current_lane,
        "remaining_junction_ids": list(status.remaining_junction_ids),
        "passed_junction_ids": list(status.passed_junction_ids),
        "source": status.source,
        "updated_at": status.updated_at.isoformat(),
        "junction_ids": list(route.junction_ids),
        "lane_names": list(route.lane_names),
    }


def _render_green_corridor_timeline(
    container: object,
    route_state: dict[str, object],
    signal_snapshot: SignalSnapshot | None,
) -> None:
    """Render an Emergency Journey Tracker from validated coordinator route state."""
    junction_ids = [str(value) for value in route_state.get("junction_ids", [])]
    passed = [str(value) for value in route_state.get("passed_junction_ids", [])]
    status = str(route_state.get("status", "INACTIVE"))
    current = route_state.get("current_junction_id")
    current_id = str(current) if current is not None else None

    if status == "COMPLETED":
        passed = junction_ids
        current_id = None
    elif status == "CANCELLED":
        current_id = None

    next_junction = None
    remaining = [str(value) for value in route_state.get("remaining_junction_ids", [])]
    if remaining:
        next_junction = remaining[0]

    route_lane = route_state.get("current_lane")
    priority_lane = str(route_lane) if route_lane else "Not assigned"

    if status == "COMPLETED" or status == "CANCELLED":
        emergency_status = "NORMAL ADAPTIVE RECOVERY"
    elif signal_snapshot is not None:
        emergency_status = signal_snapshot.emergency_status
    else:
        emergency_status = "NO LIVE SIGNAL OBSERVATION"

    container.markdown("#### Emergency Journey Tracker")
    container.caption(
        "Journey progress is updated only after a validated junction-pass event or route completion."
    )

    cards = container.columns(len(junction_ids) if junction_ids else 3)
    for index, junction_id in enumerate(junction_ids):
        if junction_id in passed:
            stage = "completed"
            marker = "✓"
            stage_label = "COMPLETED"
        elif junction_id == current_id:
            stage = "active"
            marker = str(index + 1)
            stage_label = "CURRENT PRIORITY"
        else:
            stage = "pending"
            marker = str(index + 1)
            stage_label = "PENDING"

        cards[index].markdown(
            f"""
            <div class="journey-node {stage}">
                <div class="journey-marker">{marker}</div>
                <div class="journey-junction">{junction_id}</div>
                <div class="journey-stage">{stage_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    detail_cols = container.columns(4)
    detail_cols[0].metric("Current junction", current_id or ("Complete" if status == "COMPLETED" else "None"))
    detail_cols[1].metric("Next junction", next_junction or "No next junction")
    detail_cols[2].metric("Priority lane", priority_lane)
    detail_cols[3].metric("Emergency signal", emergency_status)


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
        "🚗 Vehicles detected",
        total_vehicles if available else "Unavailable",
        f"{len(available)}/{junction_count} junctions reporting",
    )
    kpi_cols[1].metric(
        "🛣️ Total PCU",
        f"{total_pcu:.1f}" if available else "Unavailable",
        "Calculated from fresh video detections",
    )
    kpi_cols[2].metric(
        "🚦 Current congestion",
        worst_level,
        "Among fresh junction samples" if available else "No fresh observations",
    )
    kpi_cols[3].metric(
        "📡 Reporting junctions",
        f"{len(available)}/{junction_count}",
        "Fresh samples; not field equipment health",
    )


def _render_junction_cards(
    summary_rows: list[dict[str, object]],
    container: object | None = None,
) -> None:
    """Render one readable overview card per configured junction."""
    if not summary_rows:
        return

    parent = container if container is not None else st
    columns = parent.columns(min(len(summary_rows), 3))
    for index, row in enumerate(summary_rows):
        column = columns[index % len(columns)]
        card = column.container(border=True)
        status = str(row["Data status"])
        available = status == "AVAILABLE"
        vehicle_count = row["Vehicles in sample"] if available else "Unavailable"
        total_pcu = row["Total PCU"] if available else "Unavailable"
        congestion = row["Worst lane congestion"] if available else "Unavailable"
        active_signal = row["Active signal"] if available else "Unavailable"

        card.markdown(f"#### 🚦 {row['Junction']}")
        card.caption(f"Data availability: **{status}**")
        values = card.columns(2)
        values[0].markdown("**Vehicles detected**")
        values[0].markdown(f"### {vehicle_count}")
        values[1].markdown("**PCU**")
        values[1].markdown(f"### {total_pcu}")
        card.markdown(f"**Congestion:** {congestion}")
        card.markdown(f"**Active signal:** {active_signal}")
        if not available:
            card.caption(
                "No fresh observation is available; traffic values are unavailable, "
                "not zero."
            )


def _signal_states_by_direction(
    snapshot: SignalSnapshot | None,
) -> dict[str, tuple[str | None, str]]:
    """Map controller lane states to directions only when the lane name is unambiguous."""
    result: dict[str, tuple[str | None, str]] = {}
    lane_states = snapshot.lane_states if snapshot is not None else {}
    for direction in SIGNAL_DIRECTIONS:
        matches = [
            (lane_name, state)
            for lane_name, state in lane_states.items()
            if direction.casefold() in lane_name.casefold()
        ]
        if len(matches) != 1:
            result[direction] = (None, "Unavailable")
            continue
        lane_name, state = matches[0]
        result[direction] = (
            (lane_name, state) if state in SIGNAL_BADGE else (lane_name, "Unavailable")
        )
    return result


def _ambulance_signal_state(
    status: AmbulanceFrameStatus | None,
    snapshot: SignalSnapshot | None,
    emergency_status: str | None = None,
) -> str:
    """Translate detector and controller states into clear dashboard language."""
    if status is None or not status.model_available:
        return "Model unavailable"
    if snapshot is not None and snapshot.emergency_status == "RECOVERING":
        return "Emergency cleared — safe recovery"
    if (
        status.request_active
        and snapshot is not None
        and snapshot.emergency_status == "ACTIVE"
        and snapshot.emergency_source == "ai_ambulance_detection"
        and snapshot.emergency_lane == status.lane_name
    ):
        if snapshot.phase == "GREEN" and snapshot.active_lane == status.lane_name:
            return "Emergency priority active"
        return "Emergency priority requested"
    if emergency_status == "AI PRIORITY DISABLED" and status.state in (
        "CONFIRMED",
        "LANE_UNCERTAIN",
    ):
        return "Confirmed ambulance — priority disabled"
    return {
        "MONITORING": "Monitoring",
        "POSSIBLE": "Possible ambulance",
        "CONFIRMED": "Confirmed ambulance",
        "LANE_UNCERTAIN": "Confirmed ambulance — lane uncertain",
        "STALE": "Detection temporarily stale",
        "MODEL_UNAVAILABLE": "Model unavailable",
    }.get(status.state, status.state.replace("_", " ").title())


def _render_ambulance_monitoring(
    container: object,
    model: AmbulanceDetector,
    status: AmbulanceFrameStatus | None,
    snapshot: SignalSnapshot | None,
    junction_id: str,
    event_records: list[dict[str, object]],
    emergency_status: str | None = None,
) -> None:
    """Show only real custom-model results and confirmed controller actions."""
    with container.container():
        if model.model is None:
            container.warning(
                "Ambulance detection is not configured. Please prepare and train the "
                "custom model."
            )
            if model.model_error:
                container.caption(model.model_error)
        else:
            state = _ambulance_signal_state(status, snapshot, emergency_status)
            if status and status.state == "LANE_UNCERTAIN":
                container.warning(
                    status.message or "Lane is uncertain; no priority request was sent."
                )
            elif status and status.state == "POSSIBLE":
                container.info("Possible ambulance — waiting for consecutive-frame confirmation.")
            elif state == "Emergency priority active":
                container.success(f"{state} at {junction_id}.")
            elif state == "Emergency priority requested":
                container.warning(f"{state}; yellow/all-red clearance is in progress.")
            else:
                container.info(state)

        if status is None:
            container.caption("Start a video simulation to monitor ambulance detections.")
        else:
            confidence = (
                f"{status.confidence:.1%}" if status.confidence is not None else "Unavailable"
            )
            confirmation = (
                f"{status.consecutive_frames}/{status.required_frames}"
                if status.required_frames
                else "Unavailable"
            )
            cols = container.columns(4)
            cols[0].markdown(f"**Confidence**  \n{confidence}")
            cols[1].markdown(
                f"**Detected lane**  \n{status.lane_name or 'Uncertain'}"
            )
            cols[2].markdown(f"**Junction**  \n{junction_id}")
            cols[3].markdown(f"**Frame confirmation**  \n{confirmation}")
            container.caption(
                f"Status: **{_ambulance_signal_state(status, snapshot, emergency_status)}** · "
                f"Emergency source: `ai_ambulance_detection` when confirmed."
            )

        container.subheader("Ambulance event history")
        if event_records:
            event_df = pd.DataFrame(event_records).rename(
                columns={
                    "timestamp": "Timestamp (UTC)",
                    "junction_id": "Junction ID",
                    "detection_status": "Detection status",
                    "emergency_status": "Emergency status",
                    "priority_lane": "Priority lane",
                    "signal_phase": "Signal phase",
                }
            )
            container.dataframe(
                event_df,
                column_config={
                    "Timestamp (UTC)": st.column_config.TextColumn(
                        "Timestamp (UTC)", width="large"
                    ),
                    "Junction ID": st.column_config.TextColumn(
                        "Junction ID", width="medium"
                    ),
                },
                width="stretch",
                hide_index=True,
            )
        else:
            container.caption("No ambulance events recorded in this session.")


def build_fairness_monitoring_rows(
    snapshot: SignalSnapshot | None,
    cycle_history: list[dict[str, object]],
    junction_id: str,
) -> list[dict[str, object]]:
    """Summarize controller fairness data without changing signal state."""
    if snapshot is None:
        return []

    junction_records = [
        record
        for record in cycle_history
        if str(record.get("junction_id", "")) == junction_id
    ]
    lane_last_green: dict[str, str] = {}
    for record in junction_records:
        lane_name = str(record.get("Green Lane", ""))
        timestamp = record.get("timestamp")
        if lane_name:
            lane_last_green[lane_name] = str(timestamp) if timestamp is not None else "Unavailable"

    rows: list[dict[str, object]] = []
    for lane_name in snapshot.lane_states:
        skipped = int(snapshot.skipped_cycles.get(lane_name, 0))
        rows.append(
            {
                "Lane": lane_name,
                "Skipped cycles": skipped,
                "Last green timestamp (UTC)": lane_last_green.get(lane_name, "Unavailable"),
                "Longest waiting lane": (
                    "YES"
                    if skipped == max(snapshot.skipped_cycles.values(), default=0)
                    and skipped > 0
                    else "NO"
                ),
                "Current state": snapshot.lane_states.get(lane_name, "Unavailable"),
            }
        )
    return rows


def count_anti_starvation_interventions(
    cycle_history: list[dict[str, object]],
    junction_id: str,
) -> int:
    """Count recorded controller decisions that explicitly used starvation prevention."""
    return sum(
        1
        for record in cycle_history
        if str(record.get("junction_id", "")) == junction_id
        and "starvation" in str(record.get("Reason", "")).casefold()
    )


def _build_lane_decision_rows(
    snapshot: SignalSnapshot,
    lane_densities: dict[str, object],
) -> list[dict[str, object]]:
    """Build dashboard rows from actual snapshot and PCU values."""
    rows: list[dict[str, object]] = []
    for lane_name, lane_state in snapshot.lane_states.items():
        density = lane_densities.get(lane_name)
        pcu = getattr(density, "pcu_score", None)
        rows.append(
            {
                "Lane": lane_name,
                "PCU demand": round(float(pcu), 2) if pcu is not None else None,
                "Signal state": lane_state,
                "Skipped cycles": int(snapshot.skipped_cycles.get(lane_name, 0)),
                "Allocated green (s)": (
                    snapshot.assigned_green_seconds
                    if lane_name == snapshot.active_lane
                    else None
                ),
                "Priority": (
                    "CURRENT GREEN"
                    if lane_name == snapshot.active_lane
                    else "WAITING"
                ),
            }
        )
    return rows


def _render_decision_explanation(
    container: object,
    snapshot: SignalSnapshot | None,
    lane_densities: dict[str, object] | None,
) -> None:
    """Explain the current signal decision using controller-generated values."""
    container.markdown("#### Explainable signal decision")
    if snapshot is None:
        container.info("No fresh signal decision is available.")
        return

    densities = lane_densities or {}
    reason = snapshot.selection_reason
    reason_lower = reason.casefold()

    if snapshot.emergency_lane is not None:
        explanation = (
            f"Emergency priority is active for **{snapshot.emergency_lane}**. "
            f"Source: **{snapshot.emergency_source}**; status: **{snapshot.emergency_status}**. "
            "Yellow/all-red clearance and the configured emergency timeout preserve safe transitions."
        )
    elif "starvation" in reason_lower:
        explanation = (
            f"**Anti-starvation rule applied:** {reason}. "
            f"The threshold is {snapshot.skipped_cycles.get(snapshot.active_lane, 0)} skipped cycle(s) "
            "observed at the decision point."
        )
    elif "highest demand" in reason_lower:
        explanation = (
            f"**Highest traffic demand:** {reason}. "
            "The adaptive duration is calculated from the selected lane's PCU demand, bounded by the configured minimum and maximum green times."
        )
    elif "active demand only" in reason_lower:
        explanation = f"**Demand-based repeat:** {reason}. The repeat was allowed within the controller's repeat cap."
    elif "round-robin" in reason_lower or "fixed" in reason_lower:
        explanation = f"**Fair rotation:** {reason}. No higher-demand lane changed the established selection."
    else:
        explanation = f"**Controller reason:** {reason}."

    container.markdown(
        f"**Active lane:** `{snapshot.active_lane}` · **Phase:** `{snapshot.phase}` · "
        f"**Mode:** `{snapshot.mode.upper()}` · **Cycle:** `{snapshot.cycle_count}`"
    )
    container.info(explanation)

    rows = _build_lane_decision_rows(snapshot, densities)
    container.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    container.caption(
        f"Allocated green: **{snapshot.assigned_green_seconds:.1f}s** · "
        f"Remaining phase: **{snapshot.remaining_seconds:.1f}s** · "
        f"Anti-starvation limit: **{max(snapshot.skipped_cycles.values(), default=0)}** observed wait counter(s)."
    )


def _render_signal_board(container: object, snap: SignalSnapshot | None) -> None:
    """Render the current controller state for each mapped cardinal direction."""
    if snap is None:
        container.info(
            "Signal controller not active; no fresh signal-state data is available."
        )
    with container.container():
        if snap is not None:
            container.caption(
                f"**Mode:** `{snap.mode.upper()}` · **Cycle:** `{snap.cycle_count}` · "
                f"**Reason:** {snap.selection_reason}"
            )
        direction_states = _signal_states_by_direction(snap)
        arms = []
        for direction in SIGNAL_DIRECTIONS:
            lane_name, state = direction_states[direction]
            state_class = state.casefold() if state in SIGNAL_BADGE else "unavailable"
            lights = "".join(
                f'<span class="signal-light {color}{" on" if state == color.upper() else ""}"></span>'
                for color in ("red", "yellow", "green")
            )
            lane_label = html.escape(lane_name or "No mapped controller lane")
            arms.append(
                f'<div class="signal-arm {direction.casefold()}">'
                f'<strong>{direction.upper()}</strong>'
                f'<div class="signal-lights">{lights}</div>'
                f'<span class="signal-state {state_class}">{html.escape(state)}</span>'
                f'<small>{lane_label}</small></div>'
            )
        container.markdown(
            '<div class="signal-board">'
            f'{arms[0]}{arms[1]}{arms[2]}{arms[3]}'
            '<div class="signal-center">JUNCTION</div>'
            '</div>',
            unsafe_allow_html=True,
        )


def _render_emergency_status(container: object, analysis: FrameTrafficAnalysis) -> None:
    """Show emergency input provenance without implying visual ambulance detection."""
    lane_text = (
        f" Priority lane: **{analysis.emergency_priority_lane}**."
        if analysis.emergency_priority_lane
        else ""
    )
    if analysis.emergency_status == "DISABLED":
        if (
            analysis.ambulance_status is not None
            and analysis.ambulance_status.model_available
        ):
            container.info(
                "Ambulance model is monitoring; no emergency priority request is active."
            )
        else:
            container.info("Emergency priority is disabled.")
    elif analysis.emergency_status == "EXTERNAL INPUT NOT CONNECTED":
        if (
            analysis.ambulance_status is not None
            and analysis.ambulance_status.model_available
        ):
            container.info(
                "Ambulance model is monitoring. No external emergency input is connected "
                "and no priority request is active."
            )
        else:
            container.info("External emergency input is not connected.")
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
        source_text = (
            "Confirmed AI ambulance request active."
            if analysis.emergency_source == "ai_ambulance_detection"
            else "Externally supplied emergency status active."
        )
        container.success(f"{source_text}{lane_text}")
    elif analysis.emergency_status == "AI PRIORITY DISABLED":
        container.warning(
            "An ambulance was confirmed, but emergency priority is disabled."
        )
    else:
        container.caption("No active emergency input.")


def _render_emergency_events(container: object, records: list[dict[str, object]]) -> None:
    """Display timestamped emergency records retained in this session."""
    if records:
        event_df = pd.DataFrame(records).rename(
            columns={
                "timestamp": "Timestamp (UTC)",
                "junction_id": "Junction ID",
                "emergency_status": "Emergency status",
                "priority_lane": "Priority lane",
                "signal_action": "Signal action",
            }
        )
        container.dataframe(
            event_df,
            column_config={
                "Timestamp (UTC)": st.column_config.TextColumn(
                    "Timestamp (UTC)", width="large"
                ),
                "Junction ID": st.column_config.TextColumn(
                    "Junction ID", width="medium"
                ),
                "Signal action": st.column_config.TextColumn(
                    "Signal action", width="large"
                ),
            },
            width="stretch",
            hide_index=True,
        )
    else:
        container.caption("No emergency events recorded.")


def _render_analytics_dashboard(
    cfg: dict[str, object],
    junction_ids: list[str],
    stale_after_seconds: float,
    sections: dict[str, object],
    selected_junction_id: str,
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
                "Observed at (UTC)": observation["observed_at"].isoformat(),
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
                        "Observed at (UTC)": observation["observed_at"].isoformat(),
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
                    upstream_density.vehicle_count if upstream_density else None
                ),
                "Outgoing PCU": (
                    upstream_density.pcu_score if upstream_density else None
                ),
                "Incoming demand": f"{connection.to_junction} / {connection.to_lane}",
                "Incoming vehicles": (
                    downstream_density.vehicle_count if downstream_density else None
                ),
                "Incoming PCU": (
                    downstream_density.pcu_score if downstream_density else None
                ),
                "Downstream status": (
                    coordination.downstream_status if coordination else "Unavailable"
                ),
                "Downstream reason": (
                    coordination.reason if coordination else "No configured route"
                ),
            }
        )
    coordination_status_rows = [
        {
            "Junction": junction_id,
            "Traffic data": str(
                next(
                    row["Data status"]
                    for row in summary_rows
                    if row["Junction"] == junction_id
                )
            ),
            "Coordination status": coordinator.communication_status(
                junction_id,
                as_of=now,
            ),
        }
        for junction_id in junction_configs
    ]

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
                    "Recorded green starts": None,
                    "Simulation runs": 0,
                    "Mean assigned green (s)": None,
                    "Mean active-lane PCU": None,
                }
            )
    matched_mode_rows = summarize_matched_traffic_samples(
        st.session_state.traffic_observation_records
    )
    matched_samples = int(matched_mode_rows[0]["Matched samples"])

    with sections["overview"]:
        st.caption(
            "Traffic measurements come from video detections; PCU and congestion are calculated "
            "from those detections. Signal control is simulated and does not control physical "
            "traffic lights. Freshness describes video samples, not equipment health."
        )
        st.caption(
            "Recent observations and signal/emergency events are kept in this session. "
            "Congestion predictions are retained in the configured SQLite database."
        )

    overview_tab = sections["overview"]
    coordination_tab = sections["coordination"]
    signal_tab = sections["signal"]
    forecast_tab = sections["forecast"]
    emergency_tab = sections["emergency"]

    with overview_tab:
        st.dataframe(
            pd.DataFrame(summary_rows),
            column_config={
                "Junction": st.column_config.TextColumn("Junction ID", width="medium"),
                "Data status": st.column_config.TextColumn(
                    "Data availability", width="small"
                ),
                "Observed at (UTC)": st.column_config.TextColumn(
                    "Observed at (UTC)", width="large"
                ),
                "Vehicles in sample": st.column_config.NumberColumn(
                    "Vehicles", width="small"
                ),
                "Total PCU": st.column_config.NumberColumn("Total PCU", width="small"),
                "Worst lane congestion": st.column_config.TextColumn(
                    "Congestion", width="medium"
                ),
                "Active signal": st.column_config.TextColumn(
                    "Active signal", width="large"
                ),
            },
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"Freshness threshold: {stale_after_seconds:g} seconds. "
            "Vehicle counts are video-derived detections; PCU and congestion are calculated "
            "from those detections. Totals use one latest fresh sample per junction; stale or "
            "missing observations are unavailable, never treated as zero."
        )
        _render_junction_cards(summary_rows)
        current_signals = [
            row for row in signal_rows if row["Signal state"] != "Unavailable"
        ]
        if current_signals:
            st.subheader("Active signal states")
            st.dataframe(
                pd.DataFrame(current_signals),
                column_config={
                    "Junction": st.column_config.TextColumn(
                        "Junction ID", width="medium"
                    ),
                    "Observed at (UTC)": st.column_config.TextColumn(
                        "Observed at (UTC)", width="large"
                    ),
                    "Lane": st.column_config.TextColumn("Signal lane", width="large"),
                    "Signal state": st.column_config.TextColumn(
                        "Controller state", width="medium"
                    ),
                },
                width="stretch",
                hide_index=True,
            )

    with coordination_tab:
        st.subheader("Configured junctions")
        st.dataframe(
            pd.DataFrame(coordination_status_rows),
            width="stretch",
            hide_index=True,
        )
        st.subheader("Junction comparison")
        st.dataframe(
            pd.DataFrame(summary_rows),
            column_config={
                "Junction": st.column_config.TextColumn("Junction ID", width="medium"),
                "Observed at (UTC)": st.column_config.TextColumn(
                    "Observed at (UTC)", width="large"
                ),
            },
            width="stretch",
            hide_index=True,
        )
        st.subheader("Measured lane demand (video observations)")
        if lane_rows:
            lane_df = pd.DataFrame(lane_rows)
            st.bar_chart(
                lane_df.pivot_table(
                    index="Lane", columns="junction_id", values="PCU", aggfunc="first"
                )
            )
            st.dataframe(
                lane_df,
                column_config={
                    "junction_id": st.column_config.TextColumn(
                        "Junction ID", width="medium"
                    ),
                    "Observed at (UTC)": st.column_config.TextColumn(
                        "Observed at (UTC)", width="large"
                    ),
                    "Lane": st.column_config.TextColumn("Lane name", width="large"),
                },
                width="stretch",
                hide_index=True,
            )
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
        st.subheader("Green corridor progress")
        corridor_cfg = cfg.get("green_corridor", {})
        corridor_cfg = corridor_cfg if isinstance(corridor_cfg, dict) else {}
        route_id = str(corridor_cfg.get("route_id", "GREEN-CORRIDOR-1"))
        configured_junction_ids = tuple(
            str(value)
            for value in corridor_cfg.get(
                "junction_ids",
                ("JUNCTION-1", "JUNCTION-2", "JUNCTION-3"),
            )
        )
        configured_lane_names = tuple(
            str(value)
            for value in corridor_cfg.get(
                "lane_names",
                (
                    "Lane 2 (East)",
                    "Lane 1 (North)",
                    "Lane 1 (North)",
                ),
            )
        )

        route_state = st.session_state.green_corridor_route
        if isinstance(route_state, dict):
            route = EmergencyRoute(
                route_id=str(route_state["route_id"]),
                junction_ids=tuple(str(value) for value in route_state["junction_ids"]),
                lane_names=tuple(str(value) for value in route_state["lane_names"]),
                source=str(route_state["source"]),
            )
            if str(route_state["status"]) == "ACTIVE":
                try:
                    coordinator.add_route(route)
                    for passed_junction in route_state.get("passed_junction_ids", []):
                        coordinator.apply_arrival(
                            EmergencyArrivalUpdate(
                                route_id=route.route_id,
                                arrived_junction_id=str(passed_junction),
                                timestamp=datetime.now(timezone.utc),
                                source=route.source,
                            )
                        )
                except (ValueError, KeyError):
                    route_state = None
                    st.session_state.green_corridor_route = None

        if isinstance(route_state, dict):
            status = str(route_state["status"])
            current = route_state.get("current_junction_id")
            next_ids = route_state.get("remaining_junction_ids", [])
            next_junction = next_ids[0] if next_ids else None
            route_lane = route_state.get("current_lane")
            status_color = "ACTIVE" if status == "ACTIVE" else status

            status_cols = st.columns(4)
            status_cols[0].metric("Corridor status", status_color)
            status_cols[1].metric("Current junction", current or ("Complete" if status == "COMPLETED" else "None"))
            status_cols[2].metric("Next junction", next_junction or "No next junction")
            status_cols[3].metric("Priority lane", route_lane or "None")

            tracker_junction = current or selected_junction_id
            tracker_observation = latest.get(tracker_junction)
            tracker_analysis = (
                tracker_observation.get("analysis")
                if isinstance(tracker_observation, dict)
                else None
            )
            tracker_snapshot = (
                tracker_analysis.signal_snapshot
                if isinstance(tracker_analysis, FrameTrafficAnalysis)
                else None
            )
            _render_green_corridor_timeline(st, route_state, tracker_snapshot)

            if status == "ACTIVE":
                action_cols = st.columns(3)
                if action_cols[0].button("Mark junction passed", width="stretch", key="green_corridor_pass"):
                    try:
                        advanced = coordinator.apply_arrival(
                            EmergencyArrivalUpdate(
                                route_id=route.route_id,
                                arrived_junction_id=str(current),
                                timestamp=datetime.now(timezone.utc),
                                source=route.source,
                            )
                        )
                        st.session_state.green_corridor_route = _green_corridor_route_dict(
                            advanced,
                            route,
                        )
                        st.rerun()
                    except ValueError as error:
                        st.error(str(error))
                if action_cols[1].button("Cancel corridor", width="stretch", key="green_corridor_cancel"):
                    cancelled = coordinator.cancel_route(
                        route.route_id,
                        timestamp=datetime.now(timezone.utc),
                        reason="CANCELLED",
                    )
                    st.session_state.green_corridor_route = _green_corridor_route_dict(
                        cancelled,
                        route,
                    )
                    st.rerun()
            if status == "COMPLETED":
                st.success("Green corridor completed. Normal adaptive control has been restored.")
            elif status == "CANCELLED":
                st.warning("Green corridor cancelled. Normal adaptive control has been restored.")
        else:
            st.info(
                "No green corridor is active. AI routes start only from confirmed custom-model "
                "ambulance detections; demo routes are explicit dashboard simulation controls."
            )
            route_cols = st.columns(2)
            if route_cols[0].button("Start demo green corridor", width="stretch", key="green_corridor_demo"):
                try:
                    route = EmergencyRoute(
                        route_id=route_id,
                        junction_ids=configured_junction_ids,
                        lane_names=configured_lane_names,
                        source="demo",
                    )
                    status = coordinator.add_route(route)
                    st.session_state.green_corridor_route = _green_corridor_route_dict(status, route)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

            confirmed_tracks = {
                record.get("track_id")
                for record in st.session_state.ambulance_event_records
                if record.get("junction_id") == selected_junction_id
                and record.get("detection_status") == "CONFIRMED"
            }
            ai_start = route_cols[1].button(
                "Start AI ambulance corridor",
                width="stretch",
                key="green_corridor_ai",
                disabled=not confirmed_tracks,
                help="Available only after a confirmed ambulance track at the selected junction.",
            )
            if ai_start:
                try:
                    route = EmergencyRoute(
                        route_id=route_id,
                        junction_ids=configured_junction_ids,
                        lane_names=configured_lane_names,
                        source="ai_ambulance_detection",
                    )
                    status = coordinator.add_route(route)
                    st.session_state.green_corridor_route = _green_corridor_route_dict(status, route)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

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
            cycle_display_df = cycle_df.rename(
                columns={
                    "timestamp": "Timestamp (UTC)",
                    "junction_id": "Junction ID",
                    "Green Lane": "Green signal lane",
                }
            )
            st.dataframe(
                cycle_display_df,
                column_config={
                    "Timestamp (UTC)": st.column_config.TextColumn(
                        "Timestamp (UTC)", width="large"
                    ),
                    "Junction ID": st.column_config.TextColumn(
                        "Junction ID", width="medium"
                    ),
                    "Green signal lane": st.column_config.TextColumn(
                        "Green signal lane", width="large"
                    ),
                    "Reason": st.column_config.TextColumn("Reason", width="large"),
                },
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No signal cycle history is available.")
        if signal_rows:
            st.subheader("Latest lane allocation")
            st.dataframe(pd.DataFrame(signal_rows), width="stretch", hide_index=True)

    with signal_tab:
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
        st.caption(
            "Method: timestamp-based linear trend forecasting from prior lane PCU observations. "
            "Predictions estimate demand and do not control the signal."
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
            prediction_display_df = prediction_df.rename(
                columns={
                    "junction_id": "Junction ID",
                    "lane_name": "Lane name",
                    "issued_at": "Issued at (UTC)",
                    "target_at": "Target at (UTC)",
                    "actual_at": "Observed at (UTC)",
                }
            )
            st.dataframe(
                prediction_display_df,
                column_config={
                    "Junction ID": st.column_config.TextColumn(
                        "Junction ID", width="medium"
                    ),
                    "Lane name": st.column_config.TextColumn(
                        "Lane name", width="large"
                    ),
                    "Issued at (UTC)": st.column_config.TextColumn(
                        "Issued at (UTC)", width="large"
                    ),
                    "Target at (UTC)": st.column_config.TextColumn(
                        "Target at (UTC)", width="large"
                    ),
                    "Observed at (UTC)": st.column_config.TextColumn(
                        "Observed at (UTC)", width="large"
                    ),
                },
                width="stretch",
                hide_index=True,
            )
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
        forecast_df = pd.DataFrame(forecast_rows).rename(
            columns={
                "junction_id": "Junction ID",
                "lane_name": "Lane name",
                "data_status": "Data availability",
                "forecast_status": "Forecast status",
                "issued_at": "Issued at (UTC)",
                "target_at": "Target at (UTC)",
            }
        )
        st.dataframe(
            forecast_df,
            column_config={
                "Junction ID": st.column_config.TextColumn(
                    "Junction ID", width="medium"
                ),
                "Lane name": st.column_config.TextColumn("Lane name", width="large"),
                "Issued at (UTC)": st.column_config.TextColumn(
                    "Issued at (UTC)", width="large"
                ),
                "Target at (UTC)": st.column_config.TextColumn(
                    "Target at (UTC)", width="large"
                ),
            },
            width="stretch",
            hide_index=True,
        )
        current_observation = latest.get(selected_junction_id)
        selected_forecasts = latest_forecasts.get(selected_junction_id, {})
        if current_observation is not None and selected_forecasts:
            current_analysis = current_observation["analysis"]
            comparison_rows = [
                {
                    "Lane": lane_name,
                    "Current PCU": density.pcu_score,
                    "Forecast PCU": (
                        selected_forecasts[lane_name]["predicted_pcu"]
                        if lane_name in selected_forecasts
                        else None
                    ),
                    "Forecast status": (
                        selected_forecasts[lane_name]["status"]
                        if lane_name in selected_forecasts
                        else "Unavailable"
                    ),
                }
                for lane_name, density in current_analysis.lane_densities.items()
            ]
            st.subheader(f"Current and forecast demand — {selected_junction_id}")
            st.dataframe(
                pd.DataFrame(comparison_rows),
                width="stretch",
                hide_index=True,
            )
        history_records = [
            record
            for record in st.session_state.traffic_observation_records
            if record["junction_id"] == selected_junction_id
        ][-200:]
        if history_records:
            history_df = pd.DataFrame(history_records)
            history_df["timestamp"] = pd.to_datetime(
                history_df["timestamp"], utc=True
            )
            trend = (
                history_df.groupby("timestamp", as_index=True)["pcu"]
                .sum()
                .to_frame("Observed PCU")
                .sort_index()
            )
            st.subheader("Historical traffic trend")
            st.line_chart(trend)
        else:
            st.info("Historical traffic trend is unavailable until video observations are recorded.")

    with emergency_tab:
        st.subheader("Emergency event history")
        st.caption(
            "History includes validated external inputs and confirmed custom-model ambulance "
            "requests. Model-unavailable states never create detections."
        )
        emergency_records = list(st.session_state.analytics_emergency_events)
        if emergency_records:
            emergency_df = pd.DataFrame(emergency_records).rename(
                columns={
                    "timestamp": "Timestamp (UTC)",
                    "junction_id": "Junction ID",
                    "emergency_status": "Emergency status",
                    "priority_lane": "Priority lane",
                    "signal_action": "Signal action",
                }
            )
            st.dataframe(
                emergency_df,
                column_config={
                    "Timestamp (UTC)": st.column_config.TextColumn(
                        "Timestamp (UTC)", width="large"
                    ),
                    "Junction ID": st.column_config.TextColumn(
                        "Junction ID", width="medium"
                    ),
                    "Signal action": st.column_config.TextColumn(
                        "Signal action", width="large"
                    ),
                },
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
                emergency_records + list(st.session_state.ambulance_event_records),
                [
                    "timestamp",
                    "junction_id",
                    "emergency_status",
                    "priority_lane",
                    "signal_action",
                    "source",
                    "run_id",
                    "confidence",
                    "track_id",
                    "detection_status",
                    "signal_phase",
                    "consecutive_frames",
                    "required_frames",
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
    include_signal_controller: bool = True,
    include_congestion_predictor: bool = True,
    include_emergency: bool = True,
    include_ambulance_detector: bool = True,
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

    detector_model_path = Path(str(det_cfg.get("model_path", "models/yolov8n.pt")))
    if not detector_model_path.is_absolute():
        detector_model_path = PROJECT_ROOT / detector_model_path

    detector = get_cached_detector(
        model_path=str(detector_model_path),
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
    ambulance_cfg = cfg.get("ambulance", {})
    ambulance_detector = None
    if include_ambulance_detector and bool(ambulance_cfg.get("enabled", True)):
        ambulance_model_path = Path(str(
            ambulance_cfg.get("model_path", "models/ambulance_yolov8.pt")
        ))
        if not ambulance_model_path.is_absolute():
            ambulance_model_path = PROJECT_ROOT / ambulance_model_path

        ambulance_detector = get_cached_ambulance_detector(
            model_path=str(ambulance_model_path),
            confidence=float(ambulance_cfg.get("confidence_threshold", 0.55)),
            confirmation_frames=int(ambulance_cfg.get("confirmation_frames", 3)),
            stale_frames=int(ambulance_cfg.get("stale_frames", 5)),
            device=str(ambulance_cfg.get("device", "cpu")),
            iou_threshold=float(ambulance_cfg.get("iou_threshold", 0.30)),
        ).new_session()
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
    ) if include_signal_controller else None
    prediction_cfg = (
        selected_junction_cfg.get("prediction", cfg.get("prediction", {}))
        if isinstance(selected_junction_cfg, dict)
        else cfg.get("prediction", {})
    )
    congestion_predictor = None
    if include_congestion_predictor and bool(prediction_cfg.get("enabled", True)):
        prediction_database = str(prediction_cfg.get("database_path", "data/logs/congestion_history.sqlite3"))
        prediction_database_path = Path(prediction_database)
        if prediction_database != ":memory:" and not prediction_database_path.is_absolute():
            prediction_database_path = PROJECT_ROOT / prediction_database_path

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
            database_path=(
                ":memory:"
                if prediction_database == ":memory:"
                else str(prediction_database_path)
            ),
        )
    return TrafficAnalyzer(
        detector=detector,
        lane_counter=lane_counter,
        density_estimator=density_estimator,
        signal_controller=signal_controller,
        emergency_enabled=(
            include_emergency and bool(emergency_cfg.get("enabled", False))
        ),
        congestion_predictor=congestion_predictor,
        junction_id=junction_id or str(emergency_cfg.get("junction_id", "JUNCTION-1")),
        ambulance_detector=ambulance_detector,
        ambulance_priority_enabled=(
            include_emergency
            and bool(ambulance_cfg.get("priority_enabled", True))
        ),
    )


def _render_fixed_adaptive_experiment(
    cfg: dict[str, object],
    selected_video_path: Path | None,
    junction_id: str,
    confidence: float,
    imgsz: int,
    frame_skip: int,
    min_green: int,
    max_green: int,
    seconds_per_pcu: float,
    time_scale: float,
    max_frames_limit: int,
    video_cfg: dict[str, object],
    emergency_cfg: dict[str, object],
    stale_after_seconds: float,
) -> None:
    """Render and run a paired replay against the currently selected video and junction."""
    st.divider()
    st.header("Fixed vs Adaptive Performance Experiment")
    st.subheader("Advanced Traffic Performance Analytics")
    st.caption(
        "One video is decoded once; each processed frame's detections and lane PCU values "
        "are replayed into independent fixed and adaptive signal controllers. This is a "
        "signal-schedule simulation, not a measurement of throughput or actual waiting time."
    )

    junctions = cfg.get("junctions", {})
    available_junction_ids = (
        list(junctions.keys())
        if isinstance(junctions, dict) and junctions
        else [junction_id]
    )
    performance_columns = st.columns([1, 1.25])
    selected_performance_junction = performance_columns[0].selectbox(
        "Experiment junction",
        options=available_junction_ids,
        index=(
            available_junction_ids.index(junction_id)
            if junction_id in available_junction_ids
            else 0
        ),
        key="performance_experiment_junction",
    )
    experiment_view = performance_columns[1].selectbox(
        "Analytics view",
        options=[
            "Fixed vs Adaptive Replay",
            "Network Performance Overview",
            "Emergency Priority Comparison",
        ],
        key="performance_experiment_view",
    )
    junction_id = str(selected_performance_junction)

    latest_observations = st.session_state.latest_junction_observations
    overview_rows = []
    category_totals: dict[str, int] = {}
    for overview_junction_id in available_junction_ids:
        observation = latest_observations.get(str(overview_junction_id))
        observed_at = observation.get("observed_at") if isinstance(observation, dict) else None
        freshness = observation_status(observed_at, datetime.now(timezone.utc), stale_after_seconds)
        if not isinstance(observation, dict) or freshness != "AVAILABLE":
            overview_rows.append(
                {
                    "Junction": str(overview_junction_id),
                    "Vehicles": None,
                    "PCU": None,
                    "Congestion": "Unavailable",
                }
            )
            continue
        lane_metrics = observation.get("lane_metrics", [])
        pcu_total = sum(
            float(lane.get("PCU", 0))
            for lane in lane_metrics
            if isinstance(lane, dict)
        )
        congestion_levels = [
            str(lane.get("Density", "Unavailable"))
            for lane in lane_metrics
            if isinstance(lane, dict)
        ]
        congestion_rank = {"Low": 1, "Moderate": 2, "High": 3, "Severe": 4}
        congestion = max(
            congestion_levels,
            key=lambda level: congestion_rank.get(level, 0),
            default="Unavailable",
        )
        overview_rows.append(
            {
                "Junction": str(overview_junction_id),
                "Vehicles": observation.get("vehicle_count"),
                "PCU": round(pcu_total, 2),
                "Congestion": congestion,
            }
        )
        for lane in lane_metrics:
            if not isinstance(lane, dict):
                continue
            counts = lane.get("Counts by class", {})
            if isinstance(counts, dict):
                for category, count in counts.items():
                    category_totals[str(category).title()] = (
                        category_totals.get(str(category).title(), 0)
                        + int(count)
                    )

    if experiment_view == "Network Performance Overview":
        st.subheader("Three-junction traffic overview")
        overview_cols = st.columns(3)
        for index, row in enumerate(overview_rows):
            overview_cols[index % 3].metric(
                str(row["Junction"]),
                f"{row['Vehicles']} vehicles" if row["Vehicles"] is not None else "Unavailable",
                f"PCU {row['PCU']} · {row['Congestion']}" if row["PCU"] is not None else "No fresh observation",
            )
        overview_chart = pd.DataFrame(overview_rows).set_index("Junction")
        st.bar_chart(
            overview_chart[["Vehicles"]].dropna()
            if overview_chart["Vehicles"].notna().any()
            else overview_chart[["PCU"]].fillna(0)
        )
        if category_totals:
            category_df = pd.DataFrame(
                [{"Vehicle category": category, "Detected": count}
                 for category, count in sorted(category_totals.items())]
            ).set_index("Vehicle category")
            st.subheader("Vehicle categories")
            st.bar_chart(category_df)
        st.dataframe(
            pd.DataFrame(overview_rows),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Network values are session observations from the live analyzer. Missing or stale "
            "junction data is shown as unavailable, not invented or treated as zero."
        )
        return

    if experiment_view == "Emergency Priority Comparison":
        st.subheader("Fixed, adaptive and emergency-priority comparison")
        st.info(
            "Emergency priority is measured by controller state and safe clearance, not by "
            "real-world throughput or waiting time in the current system."
        )
        corridor_state = st.session_state.green_corridor_route
        if isinstance(corridor_state, dict):
            comparison_rows = [
                {
                    "Mode": "Fixed-time replay",
                    "Status": "Available only after an experiment run",
                    "Measured value": "Simulation result only",
                },
                {
                    "Mode": "Adaptive replay",
                    "Status": "Available only after an experiment run",
                    "Measured value": "Simulation result only",
                },
                {
                    "Mode": "Emergency priority",
                    "Status": str(corridor_state.get("status", "Unavailable")),
                    "Measured value": (
                        f"Current: {corridor_state.get('current_junction_id') or 'Complete'} · "
                        f"Lane: {corridor_state.get('current_lane') or 'None'}"
                    ),
                },
            ]
        else:
            comparison_rows = [
                {"Mode": "Fixed-time replay", "Status": "No result", "Measured value": "Unavailable"},
                {"Mode": "Adaptive replay", "Status": "No result", "Measured value": "Unavailable"},
                {"Mode": "Emergency priority", "Status": "No active corridor", "Measured value": "Unavailable"},
            ]
        st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)
        if isinstance(st.session_state.fixed_adaptive_experiment, dict):
            result = st.session_state.fixed_adaptive_experiment
            if result.get("status") == "COMPLETED":
                st.caption("Latest fixed/adaptive experiment remains available above the emergency comparison; it does not measure emergency throughput.")
        st.caption(
            "Do not compare emergency-priority percentage improvement until the system records "
            "paired fixed/adaptive/emergency replay observations."
        )
        return

    junctions = cfg.get("junctions", {})
    junction_cfg = (
        junctions.get(junction_id, cfg)
        if isinstance(junctions, dict)
        else cfg
    )
    signal_cfg = (
        junction_cfg.get("signal", cfg.get("signal", {}))
        if isinstance(junction_cfg, dict)
        else cfg.get("signal", {})
    )
    lanes_cfg = (
        junction_cfg.get("lanes", cfg.get("lanes", {}))
        if isinstance(junction_cfg, dict)
        else cfg.get("lanes", {})
    )
    lane_names = list(lanes_cfg.keys()) if isinstance(lanes_cfg, dict) else []
    configured_fixed_seconds = float(
        signal_cfg.get("fixed_timer_seconds", 30)
        if isinstance(signal_cfg, dict)
        else 30
    )
    fixed_timer_seconds = st.number_input(
        "Fixed green duration (seconds)",
        min_value=1.0,
        max_value=180.0,
        value=min(180.0, max(1.0, configured_fixed_seconds)),
        step=1.0,
        key="fixed_adaptive_experiment_fixed_seconds",
        help="One fixed-time green allocation per lane; yellow/all-red clearances remain configured.",
    )
    max_frames = int(max_frames_limit) if max_frames_limit > 0 else None
    st.write(
        {
            "Video": selected_video_path.name if selected_video_path else "Unavailable",
            "Junction": junction_id,
            "Lanes": lane_names,
            "Frame skip": frame_skip,
            "Resize width": int(video_cfg.get("resize_width", 960)),
            "Signal time scale": time_scale,
            "Maximum frames": max_frames if max_frames is not None else "Full video",
            "Fixed green duration (s)": fixed_timer_seconds,
            "Adaptive green bounds (s)": f"{min_green}–{max_green}",
            "Adaptive seconds per PCU": seconds_per_pcu,
            "Clearance timing (yellow/all-red seconds)": (
                f"{signal_cfg.get('yellow_seconds', 3)}/"
                f"{signal_cfg.get('all_red_seconds', 1)}"
                if isinstance(signal_cfg, dict)
                else "3/1"
            ),
            "Initial signal state": f"{lane_names[0]} GREEN" if lane_names else "Unavailable",
            "Detector confidence / image size": f"{confidence} / {imgsz}px",
        }
    )
    start_comparison = st.button(
        "▶ Start comparison",
        type="primary",
        disabled=selected_video_path is None,
        key="start_fixed_adaptive_experiment",
    )

    if start_comparison and selected_video_path is not None:
        st.session_state.fixed_adaptive_experiment = None
        st.session_state.fixed_adaptive_experiment_status = "RUNNING"
        st.session_state.fixed_adaptive_experiment_error = None
        try:
            video_identifier = identify_video(selected_video_path)
            analyzer = _build_analyzer_from_sidebar(
                cfg=cfg,
                confidence=confidence,
                imgsz=imgsz,
                signal_mode="adaptive",
                min_green=min_green,
                max_green=max_green,
                seconds_per_pcu=seconds_per_pcu,
                emergency_cfg=emergency_cfg,
                junction_id=junction_id,
                include_signal_controller=False,
                include_congestion_predictor=False,
                include_emergency=False,
                include_ambulance_detector=False,
            )
            signal_settings = {
                "min_green_seconds": min_green,
                "max_green_seconds": max_green,
                "base_green_seconds": min_green,
                "seconds_per_pcu": seconds_per_pcu,
                "yellow_seconds": (
                    signal_cfg.get("yellow_seconds", 3)
                    if isinstance(signal_cfg, dict)
                    else 3
                ),
                "all_red_seconds": (
                    signal_cfg.get("all_red_seconds", 1)
                    if isinstance(signal_cfg, dict)
                    else 1
                ),
                "fixed_timer_seconds": fixed_timer_seconds,
                "signal_time_scale": time_scale,
                "frame_skip": frame_skip,
                "resize_width": int(video_cfg.get("resize_width", 960)),
                "max_frames": max_frames,
                "detector_confidence": confidence,
                "detector_imgsz": imgsz,
                "detector_target_classes": cfg.get("detector", {}).get(
                    "target_classes", {}
                ),
                "lane_polygons": lanes_cfg,
                "pcu_weights": cfg.get("pcu_weights", {}),
                "density_thresholds": cfg.get("density_thresholds", {}),
            }

            def observations() -> Iterator[TrafficObservation]:
                for event in stream_video_analysis(
                    video_path=selected_video_path,
                    analyzer=analyzer,
                    resize_width=int(video_cfg.get("resize_width", 960)),
                    frame_skip=frame_skip,
                    max_frames=max_frames,
                    signal_time_scale=time_scale,
                ):
                    yield TrafficObservation(
                        junction_id=junction_id,
                        video_identifier=video_identifier,
                        frame_index=event.frame_index,
                        video_timestamp_seconds=max(
                            0.0, (event.frame_index - 1) / event.fps
                        ),
                        elapsed_seconds=event.elapsed_seconds,
                        observed_at=event.observed_at or datetime.now(timezone.utc),
                        detected_vehicle_count=event.analysis.detection_result.total_count,
                        lane_densities=event.analysis.lane_densities,
                    )

            with st.spinner("Processing the shared video observations for both modes..."):
                result = run_fixed_adaptive_experiment(
                    observations(),
                    junction_id=junction_id,
                    video_identifier=video_identifier,
                    video_name=selected_video_path.name,
                    lane_names=lane_names,
                    signal_settings=signal_settings,
                )
            st.session_state.fixed_adaptive_experiment = result
            st.session_state.fixed_adaptive_experiment_status = str(result["status"])
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.session_state.fixed_adaptive_experiment_status = "FAILED"
            st.session_state.fixed_adaptive_experiment_error = str(error)

    result = st.session_state.fixed_adaptive_experiment
    st.markdown(
        f"**Experiment status:** `{st.session_state.fixed_adaptive_experiment_status}`"
    )
    if st.session_state.fixed_adaptive_experiment_error:
        st.error(st.session_state.fixed_adaptive_experiment_error)
    if not isinstance(result, dict):
        if selected_video_path is None:
            st.info("Select a sample video or upload an .mp4 video to start an experiment.")
        return
    if result["status"] == "NO DATA":
        st.warning("The video opened, but no frames were processed. Experiment metrics are unavailable.")

    st.caption(
        f"Experiment `{result['experiment_id']}` · Junction `{result['junction_id']}` · "
        f"Video `{result['video_name']}` ({str(result['video_identifier'])[:20]}…) · "
        f"{result['frame_count']} frames · "
        f"{result['started_at_utc']} to {result['completed_at_utc']}"
    )
    st.subheader("Fixed versus adaptive KPI comparison")
    comparison_df = pd.DataFrame(result["comparisons"])
    comparison_df["Metric"] = comparison_df["Metric"].replace(
        {
            "total_detected_vehicles": "Cumulative frame detections",
            "total_pcu": "Total observed PCU samples",
            "total_assigned_green_seconds": "Total scheduled green allocation (s)",
            "completed_signal_cycles": "Completed same-lane signal cycles",
            "average_signal_cycle_duration_seconds": "Average complete cycle duration (s)",
            "estimated_red_delay_seconds": "Estimated red-light delay (s)",
        }
    )
    st.dataframe(comparison_df, width="stretch", hide_index=True)
    st.caption(
        "Vehicle counts are cumulative frame detections, not unique tracked vehicles. "
        "PCU is the sum of lane PCU observations across processed frames. Percentage "
        "difference uses fixed mode as the reference and is unavailable when its value is zero."
    )
    st.caption(
        f"Missing detection frames: {result['missing_detection_observation_frames']} · "
        f"Frames with incomplete lane observations: "
        f"{result['missing_lane_observation_frames']}. For control decisions only, missing "
        "lane PCU carries forward its last observation; a lane with no prior value is omitted."
    )

    st.subheader("Lane-wise comparison")
    st.caption(
        "Observed lane counts and PCU demand are identical shared inputs shown for both modes; "
        "their differences are zero where available. Green allocation and cycle metrics are "
        "controller outcomes."
    )
    lane_results = pd.DataFrame(result["lane_results"])
    st.dataframe(lane_results, width="stretch", hide_index=True)
    if result["frame_count"]:
        allocation_chart = lane_results.set_index("Lane")[
            ["Fixed assigned green (s)", "Adaptive assigned green (s)"]
        ]
        st.subheader("Green-time allocation")
        st.bar_chart(allocation_chart)

        green_start_records = result.get("green_start_records", [])
        if green_start_records:
            timeline_rows = [
                {
                    "Simulation elapsed (s)": float(record["simulation_elapsed_seconds"]),
                    "Lane": str(record["lane_name"]),
                    "Mode": str(record["mode"]),
                    "Green duration (s)": float(record["duration_seconds"]),
                }
                for record in green_start_records
            ]
            st.subheader("Signal grant timeline")
            timeline_df = pd.DataFrame(timeline_rows)
            timeline_pivot = timeline_df.pivot_table(
                index="Simulation elapsed (s)",
                columns="Mode",
                values="Green duration (s)",
                aggfunc="mean",
            ).sort_index()
            st.line_chart(timeline_pivot)
        mode_results = result["mode_results"]
        cycle_chart = pd.DataFrame(
            [
                {
                    "Mode": "Fixed",
                    "Completed cycles": mode_results["fixed"]["completed_signal_cycles"],
                    "Average complete cycle (s)": mode_results["fixed"][
                        "average_signal_cycle_duration_seconds"
                    ],
                },
                {
                    "Mode": "Adaptive",
                    "Completed cycles": mode_results["adaptive"]["completed_signal_cycles"],
                    "Average complete cycle (s)": mode_results["adaptive"][
                        "average_signal_cycle_duration_seconds"
                    ],
                },
            ]
        ).set_index("Mode")
        st.subheader("Signal-cycle comparison")
        st.bar_chart(cycle_chart)
        st.subheader("Estimated red-delay comparison")
        delay_chart = pd.DataFrame(
            {
                "Estimated mean red delay (s)": {
                    mode.title(): mode_results[mode]["estimated_red_delay_seconds"]
                    for mode in ("fixed", "adaptive")
                }
            }
        )
        if delay_chart["Estimated mean red delay (s)"].notna().any():
            st.bar_chart(delay_chart)
        else:
            st.info("Estimated red delay is unavailable: no complete same-lane cycles were observed.")
    st.warning(str(result["red_delay_assumptions"]))
    st.caption(str(result["green_allocation_assumption"]))
    st.info(str(result["interpretation"]))
    st.download_button(
        "⬇ Download experiment configuration and results CSV",
        data=experiment_to_csv_bytes(result),
        file_name=f"fixed_adaptive_experiment_{result['experiment_id']}.csv",
        mime="text/csv",
        key="download_fixed_adaptive_experiment",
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
    ambulance_cfg = cfg.get("ambulance", {})
    dashboard_cfg = cfg.get("dashboard", {})
    stale_after_seconds = float(dashboard_cfg.get("stale_after_seconds", 300))
    junction_configs = cfg.get("junctions")
    available_junction_ids = (
        list(junction_configs.keys())
        if isinstance(junction_configs, dict) and junction_configs
        else [str(emergency_cfg.get("junction_id", "JUNCTION-1"))]
    )

    ambulance_model = (
        get_cached_ambulance_detector(
            model_path=str(
                ambulance_cfg.get("model_path", "models/ambulance_yolov8.pt")
            ),
            confidence=float(ambulance_cfg.get("confidence_threshold", 0.55)),
            confirmation_frames=int(ambulance_cfg.get("confirmation_frames", 3)),
            stale_frames=int(ambulance_cfg.get("stale_frames", 5)),
            device=str(ambulance_cfg.get("device", "cpu")),
            iou_threshold=float(ambulance_cfg.get("iou_threshold", 0.30)),
        )
        if bool(ambulance_cfg.get("enabled", True))
        else AmbulanceDetector(model_path="models/ambulance_yolov8.pt")
    )

    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --theme-bg: #120D20;
            --theme-content: #1A1230;
            --theme-sidebar: #170F29;
            --theme-card: #26163F;
            --theme-card-secondary: #32194D;
            --electric-purple: #A855F7;
            --bright-violet: #9333EA;
            --neon-purple: #C084FC;
            --hot-pink: #FF4D9D;
            --electric-pink: #F000B8;
            --bright-magenta: #E879F9;
            --accent-highlight: #FF80C8;
            --text-main: #FFFFFF;
            --text-secondary: #E9D5FF;
            --theme-border: #713A91;
        }
        *, *::before, *::after { box-sizing: border-box; }
        html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
            background-color: var(--theme-bg);
            color: var(--text-main);
        }
        [data-testid="stAppViewContainer"] > .main {
            background:
                radial-gradient(ellipse at 12% 0%, rgba(168, 85, 247, 0.16), transparent 36%),
                radial-gradient(ellipse at 92% 18%, rgba(240, 0, 184, 0.09), transparent 30%),
                var(--theme-content);
        }
        [data-testid="stHeader"] {
            background-color: rgba(18, 13, 32, 0.96);
        }
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div,
        [data-testid="stSidebar"] > div > div {
            background-color: var(--theme-sidebar);
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid var(--theme-border);
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: var(--text-secondary);
        }
        .main .block-container {
            width: 100%; max-width: 1540px; padding: 1.5rem 2rem 3rem;
        }
        [data-testid="stMetric"] {
            background:
                linear-gradient(145deg, rgba(168, 85, 247, 0.17), rgba(240, 0, 184, 0.09)),
                var(--theme-card);
            border: 1px solid var(--theme-border);
            border-top: 4px solid var(--electric-purple);
            border-radius: 14px;
            min-height: 132px; height: auto; overflow: visible;
            padding: 16px 18px;
            box-shadow: 0 7px 22px rgba(8, 9, 18, 0.32), 0 0 14px rgba(168, 85, 247, 0.12);
            transition: border-color 140ms ease, box-shadow 140ms ease, transform 140ms ease;
        }
        [data-testid="stMetric"]:hover {
            border-color: var(--hot-pink);
            box-shadow: 0 9px 26px rgba(8, 9, 18, 0.36), 0 0 19px rgba(255, 77, 157, 0.22);
            transform: translateY(-1px);
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])
        > [data-testid="column"]:nth-child(4n + 2) [data-testid="stMetric"] {
            border-top-color: var(--hot-pink);
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])
        > [data-testid="column"]:nth-child(4n + 3) [data-testid="stMetric"] {
            border-top-color: var(--bright-magenta);
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])
        > [data-testid="column"]:nth-child(4n) [data-testid="stMetric"] {
            border-top-color: var(--electric-pink);
        }
        [data-testid="stMetricLabel"] {
            color: var(--accent-highlight); white-space: normal !important;
            overflow-wrap: anywhere; font-size: 0.92rem; line-height: 1.35;
        }
        [data-testid="stMetricValue"] {
            color: var(--text-main);
            white-space: normal !important; overflow-wrap: anywhere;
            font-size: clamp(1.55rem, 2.2vw, 2.35rem); line-height: 1.18;
        }
        [data-testid="stMetricDelta"] {
            color: var(--hot-pink) !important;
            white-space: normal !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--theme-card-secondary);
            border-color: var(--theme-border) !important;
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(8, 9, 18, 0.16);
        }
        [data-testid="stDataFrame"] {
            background-color: var(--theme-content);
            border: 1px solid var(--theme-border);
            border-radius: 10px;
            max-width: 100%;
            overflow-x: auto;
        }
        [data-testid="stTable"] {
            color: var(--text-main);
            background-color: var(--theme-content);
            border: 1px solid var(--theme-border);
            border-radius: 10px;
            overflow-x: auto;
        }
        [data-testid="stTable"] th {
            color: var(--neon-purple);
            background-color: var(--theme-card);
        }
        [data-testid="stTable"] tbody tr:nth-child(even) {
            background-color: rgba(240, 0, 184, 0.045);
        }
        [data-testid="stTable"] tbody tr:hover {
            background-color: rgba(240, 0, 184, 0.12);
        }
        [data-testid="stVegaLiteChart"],
        [data-testid="stArrowVegaLiteChart"],
        [data-testid="stPlotlyChart"] {
            max-width: 100%;
            background-color: var(--theme-content);
            border: 1px solid rgba(113, 58, 145, 0.9);
            border-radius: 12px;
        }
        [data-testid="stVegaLiteChart"] .role-axis .tick text,
        [data-testid="stVegaLiteChart"] .role-legend text {
            fill: var(--text-main);
        }
        [data-testid="stVegaLiteChart"] .role-axis-grid line {
            stroke: rgba(192, 132, 252, 0.28);
        }
        [data-testid="stTabs"] [role="tablist"] {
            gap: 0.35rem;
            max-width: 100%;
            overflow-x: auto;
            scrollbar-color: var(--theme-border) transparent;
            scrollbar-width: thin;
        }
        [data-testid="stTabs"] button {
            color: var(--neon-purple);
            background-color: transparent;
            font-weight: 600;
            flex: 0 0 auto;
            white-space: nowrap;
            border-radius: 9px 9px 0 0;
            transition: color 140ms ease, background-color 140ms ease, border-color 140ms ease;
        }
        [data-testid="stTabs"] button:hover {
            color: var(--text-main) !important;
            background-color: var(--bright-magenta);
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: var(--text-main) !important;
            background: linear-gradient(135deg, var(--bright-violet), var(--electric-purple));
            border-bottom: 3px solid var(--hot-pink) !important;
            box-shadow: 0 0 15px rgba(168, 85, 247, 0.28);
        }
        [data-testid="stAlert"] { border-radius: 10px; }
        h1, h2 { color: var(--neon-purple); letter-spacing: -0.02em; line-height: 1.2; }
        h3 { color: var(--hot-pink); letter-spacing: -0.02em; line-height: 1.2; }
        a { color: var(--accent-highlight); }
        [data-testid="stExpander"] {
            background-color: var(--theme-card-secondary);
            border: 1px solid var(--theme-border);
            border-radius: 12px;
            box-shadow: 0 5px 16px rgba(8, 9, 18, 0.2);
        }
        [data-testid="stExpander"] summary {
            color: var(--neon-purple);
        }
        [data-testid="stExpander"] summary:hover {
            color: var(--text-main);
            background-color: var(--hot-pink);
        }
        [data-testid="stExpander"] summary:focus-visible {
            outline: 2px solid var(--electric-purple);
            outline-offset: 2px;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] {
            background-color: var(--theme-card-secondary);
        }
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stRadio"] label,
        [data-testid="stCheckbox"] label {
            color: var(--text-secondary);
        }
        input, textarea,
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {
            color: var(--text-main);
            background-color: var(--theme-content);
            border-color: var(--theme-border);
        }
        input:focus, textarea:focus,
        [data-baseweb="select"] > div:focus-within,
        [data-baseweb="input"] > div:focus-within {
            border-color: var(--electric-purple);
            box-shadow: 0 0 0 2px var(--electric-purple);
        }
        [data-baseweb="popover"], [data-baseweb="menu"] {
            color: var(--text-main);
            background-color: var(--theme-card-secondary);
            border-color: var(--theme-border);
        }
        [data-baseweb="menu"] [role="option"]:hover,
        [data-baseweb="menu"] [role="option"][aria-selected="true"],
        [data-baseweb="menu"] [role="option"][aria-checked="true"] {
            color: var(--text-main);
            background-color: var(--bright-violet);
        }
        [data-testid="stSlider"] [role="slider"] {
            background-color: var(--hot-pink);
            border-color: var(--accent-highlight);
            box-shadow: 0 0 10px rgba(240, 0, 184, 0.4);
        }
        [data-testid="stCheckbox"] [role="checkbox"][aria-checked="true"],
        [data-testid="stRadio"] [role="radio"][aria-checked="true"] {
            background-color: var(--electric-purple);
            border-color: var(--electric-purple);
        }
        [data-testid="stCheckbox"] [role="checkbox"],
        [data-testid="stRadio"] [role="radio"] {
            border-color: var(--neon-purple);
        }
        [data-testid="stSlider"] [data-baseweb="slider"] > div:first-child {
            background-color: var(--theme-border);
        }
        [data-testid="stSlider"] [data-baseweb="slider"] > div:nth-child(2) {
            background-color: var(--electric-purple);
        }
        [data-testid="stFileUploaderDropzone"] {
            background:
                linear-gradient(135deg, rgba(168, 85, 247, 0.12), rgba(240, 0, 184, 0.08)),
                var(--theme-content);
            border: 1px dashed var(--neon-purple);
            color: var(--text-secondary);
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--hot-pink);
            box-shadow: 0 0 14px rgba(240, 0, 184, 0.2);
        }
        button[kind="primary"], [data-testid="stBaseButton-primary"] {
            color: var(--theme-sidebar) !important;
            background: linear-gradient(135deg, var(--bright-violet), var(--electric-purple));
            border: 1px solid var(--neon-purple);
            border-radius: 10px;
            font-weight: 700;
            box-shadow: 0 0 14px rgba(168, 85, 247, 0.25);
        }
        button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, var(--hot-pink), var(--electric-pink));
            border-color: var(--accent-highlight);
            color: var(--text-main) !important;
            box-shadow: 0 0 18px rgba(240, 0, 184, 0.35);
        }
        button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
            color: var(--text-secondary);
            background-color: var(--theme-card-secondary);
            border: 1px solid var(--theme-border);
            border-radius: 10px;
        }
        button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {
            color: var(--text-main);
            background-color: var(--hot-pink);
            border-color: var(--accent-highlight);
            box-shadow: 0 0 13px rgba(240, 0, 184, 0.28);
        }
        [data-testid="stDownloadButton"] button {
            border-color: var(--theme-border);
        }
        [data-testid="stDownloadButton"] button:hover {
            color: var(--text-main);
            background-color: var(--electric-pink);
            border-color: var(--accent-highlight);
        }
        button:focus-visible {
            outline: 2px solid var(--electric-purple);
            box-shadow: 0 0 0 4px rgba(168, 85, 247, 0.3);
            outline-offset: 2px;
        }
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea,
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            color: var(--text-main);
            background-color: var(--theme-content);
            border-color: var(--theme-border);
        }
        .signal-board {
            display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
            grid-template-areas: ". north ." "west center east" ". south .";
            gap: 0.65rem; max-width: 820px; margin: 0.8rem auto 1rem;
        }
        .signal-arm, .signal-center {
            min-width: 0; display: flex; flex-direction: column; align-items: center;
            justify-content: center; gap: 0.5rem; border: 1px solid var(--theme-border);
            border-radius: 12px;
            background: linear-gradient(145deg, var(--theme-card), var(--theme-card-secondary));
            padding: 0.85rem 0.6rem; text-align: center;
        }
        .signal-arm.north { grid-area: north; }
        .signal-arm.east { grid-area: east; }
        .signal-arm.south { grid-area: south; }
        .signal-arm.west { grid-area: west; }
        .signal-center { grid-area: center; color: var(--neon-purple); font-weight: 700; }
        .signal-lights { display: flex; gap: 0.42rem; }
        .signal-light { width: 1rem; height: 1rem; border-radius: 50%; opacity: 0.2; }
        .signal-light.on { opacity: 1; box-shadow: 0 0 12px currentColor; }
        .signal-light.red { color: #F87171; background: #F87171; }
        .signal-light.yellow { color: #FBBF24; background: #FBBF24; }
        .signal-light.green { color: #86EFAC; background: #86EFAC; }
        .signal-state { color: var(--text-main); font-weight: 700; }
        .signal-state.unavailable { color: var(--text-secondary); }
        .signal-arm small { color: var(--text-secondary); overflow-wrap: anywhere; }
        @media (max-width: 700px) {
            .main .block-container { padding: 1rem 0.8rem 2rem; }
            .signal-board { gap: 0.35rem; }
            .signal-arm, .signal-center { padding: 0.65rem 0.35rem; font-size: 0.85rem; }
            [data-testid="stTabs"] [role="tablist"] { padding-bottom: 0.2rem; }
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.75rem; }
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                flex: 1 1 calc(50% - 0.75rem) !important;
                min-width: calc(50% - 0.75rem) !important;
            }
        }
        @media (max-width: 430px) {
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                flex-basis: 100% !important;
                min-width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <style>
        :root {
            --traffic-navy: #07111f;
            --traffic-panel: #0e1b2d;
            --traffic-panel-2: #12243a;
            --traffic-blue: #2f80ed;
            --traffic-cyan: #45b7d1;
            --traffic-border: #24415f;
            --traffic-text: #f3f7fb;
            --traffic-muted: #a9b7c6;
            --traffic-success: #2dd4bf;
            --traffic-warning: #f6c85f;
            --traffic-danger: #ef6a6a;
        }

        html, body,
        [data-testid="stApp"],
        [data-testid="stAppViewContainer"] {
            background: var(--traffic-navy) !important;
            color: var(--traffic-text) !important;
        }
        [data-testid="stAppViewContainer"] > .main {
            background:
                linear-gradient(135deg, rgba(47, 128, 237, 0.055), transparent 28%),
                var(--traffic-navy) !important;
        }
        [data-testid="stHeader"] {
            background: rgba(7, 17, 31, 0.92) !important;
            border-bottom: 1px solid rgba(36, 65, 95, 0.72);
        }
        .main .block-container {
            max-width: 1520px;
            width: 100%;
            min-width: 0;
            margin: 0 auto;
            overflow-x: hidden;
            padding: 1.35rem 2.25rem 3.5rem !important;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {
            min-width: 0;
            max-width: 100%;
            overflow-x: hidden;
        }
        [data-testid="stTitle"] {
            padding: 0.25rem 0 0.4rem;
            margin-bottom: 0.15rem;
        }
        [data-testid="stTitle"] h1,
        .stTitle h1,
        h1 {
            width: 100%;
            max-width: 100%;
            color: var(--traffic-text) !important;
            font-size: clamp(1.65rem, 2.4vw, 2.25rem);
            font-weight: 720;
            letter-spacing: 0 !important;
            line-height: 1.18;
            white-space: normal;
            overflow-wrap: anywhere;
            word-break: normal;
        }
        [data-testid="stCaptionContainer"] {
            max-width: 100%;
            margin-bottom: 0.65rem;
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--traffic-muted) !important;
            line-height: 1.55;
        }

        [data-testid="stSidebar"] {
            background: #091725 !important;
            border-right: 1px solid var(--traffic-border);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #c7d3df !important;
        }

        .stTabs,
        [data-testid="stTabs"] {
            width: 100%;
            margin: 0.25rem 0 1.35rem;
        }
        .stTabs [data-baseweb="tab-list"],
        [data-testid="stTabs"] [role="tablist"] {
            display: flex;
            flex-wrap: nowrap;
            align-items: center;
            gap: 12px;
            width: 100%;
            max-width: 100%;
            overflow-x: auto;
            overflow-y: hidden;
            padding: 0.1rem 0 0.75rem;
            margin: 0;
            border: 0 !important;
            border-radius: 0;
            background: transparent !important;
            scrollbar-width: thin;
            scrollbar-color: #4c5f78 transparent;
        }
        .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar,
        [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar {
            height: 6px;
        }
        .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar-track,
        [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar-track {
            background: transparent;
        }
        .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar-thumb,
        [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar-thumb {
            background: #4c5f78;
            border-radius: 6px;
        }
        .stTabs [data-baseweb="tab"],
        [data-testid="stTabs"] button {
            flex: 0 0 auto;
            height: 48px;
            min-height: 48px;
            margin: 0 !important;
            padding: 12px 18px !important;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: #ffffff !important;
            background: #14283C !important;
            border: 1px solid #5b7188 !important;
            border-bottom: 1px solid #5b7188 !important;
            border-radius: 9px !important;
            box-shadow: 0 4px 12px rgba(3, 10, 20, 0.18);
            font-size: 0.88rem;
            font-weight: 700;
            line-height: 1.2;
            text-align: center;
            white-space: nowrap;
            letter-spacing: 0;
            transition: background-color 160ms ease, border-color 160ms ease,
                        color 160ms ease, box-shadow 160ms ease,
                        transform 160ms ease;
        }
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
            height: 0 !important;
            background: transparent !important;
        }
        .stTabs [data-baseweb="tab"][aria-selected="false"]:hover,
        [data-testid="stTabs"] button:hover {
            color: #ffffff !important;
            background: #1A3550 !important;
            border-color: #8b80d8 !important;
            box-shadow: 0 6px 16px rgba(3, 10, 20, 0.24);
            transform: translateY(-1px);
        }
        .stTabs [data-baseweb="tab"]:focus-visible,
        [data-testid="stTabs"] button:focus-visible {
            outline: 2px solid #a855f7;
            outline-offset: 3px;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            color: #ffffff !important;
            background: #7136A8 !important;
            border: 1px solid #7136A8 !important;
            border-bottom: 1px solid #7136A8 !important;
            border-radius: 9px !important;
            box-shadow: 0 7px 18px rgba(113, 54, 168, 0.32);
        }

        [data-testid="stHorizontalBlock"] {
            align-items: stretch;
            gap: 0.9rem;
            margin-bottom: 0.8rem;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            min-width: 0;
        }
        [data-testid="stMetric"] {
            width: 100%;
            min-height: 128px;
            height: 100%;
            padding: 1rem 1.05rem;
            background: var(--traffic-panel) !important;
            border: 1px solid var(--traffic-border) !important;
            border-top: 3px solid var(--traffic-blue) !important;
            border-radius: 8px;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.16);
            overflow: hidden;
        }
        [data-testid="stMetricLabel"] {
            min-height: 2.3rem;
            color: var(--traffic-muted) !important;
            font-size: 0.86rem;
            line-height: 1.3;
            white-space: normal;
        }
        [data-testid="stMetricValue"] {
            color: var(--traffic-text) !important;
            font-size: clamp(1.45rem, 2vw, 2.1rem);
            line-height: 1.15;
            white-space: normal;
        }
        [data-testid="stMetricDelta"] {
            color: var(--traffic-cyan) !important;
            white-space: normal;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            height: 100%;
            background: var(--traffic-panel) !important;
            border: 1px solid var(--traffic-border) !important;
            border-radius: 8px;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.12);
        }
        [data-testid="stExpander"] {
            background: var(--traffic-panel) !important;
            border: 1px solid var(--traffic-border) !important;
            border-radius: 8px;
        }

        h2, h3, h4 {
            color: var(--traffic-text) !important;
            letter-spacing: 0 !important;
        }
        h2, [data-testid="stSubheader"] {
            margin: 1.15rem 0 0.7rem;
        }
        [data-testid="stSubheader"] h2 {
            font-size: clamp(1.05rem, 1.4vw, 1.28rem);
            font-weight: 700;
        }
        h4 { font-size: 1rem; }

        [data-testid="stAlert"] {
            border: 1px solid var(--traffic-border);
            border-radius: 8px;
            background: var(--traffic-panel-2) !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span {
            color: var(--traffic-text) !important;
        }

        [data-testid="stDataFrame"],
        [data-testid="stTable"] {
            width: 100%;
            max-width: 100%;
            background: var(--traffic-panel) !important;
            border: 1px solid var(--traffic-border);
            border-radius: 8px;
            overflow-x: auto;
        }
        [data-testid="stTable"] th {
            background: var(--traffic-panel-2) !important;
            color: var(--traffic-text) !important;
            border-bottom: 1px solid var(--traffic-border) !important;
            font-weight: 700;
        }
        [data-testid="stTable"] td,
        [data-testid="stTable"] th {
            padding: 0.65rem 0.75rem;
            text-align: left;
            white-space: normal;
        }
        [data-testid="stTable"] tbody tr:nth-child(even) {
            background: rgba(47, 128, 237, 0.035);
        }

        [data-testid="stVegaLiteChart"],
        [data-testid="stArrowVegaLiteChart"],
        [data-testid="stPlotlyChart"] {
            width: 100%;
            max-width: 100%;
            min-height: 260px;
            background: var(--traffic-panel) !important;
            border: 1px solid var(--traffic-border);
            border-radius: 8px;
            padding: 0.35rem;
            overflow: hidden;
        }
        [data-testid="stImage"] {
            width: 100%;
            background: var(--traffic-panel);
            border: 1px solid var(--traffic-border);
            border-radius: 8px;
            overflow: hidden;
        }
        [data-testid="stImage"] img {
            width: 100% !important;
            max-height: 420px;
            object-fit: contain;
            border-radius: 7px;
        }

        button[kind="primary"],
        [data-testid="stBaseButton-primary"] {
            min-height: 44px;
            color: #ffffff !important;
            background: var(--traffic-blue) !important;
            border: 1px solid #55a0ff !important;
            border-radius: 8px;
            font-weight: 700;
        }
        button[kind="secondary"],
        [data-testid="stBaseButton-secondary"] {
            min-height: 44px;
            color: var(--traffic-text) !important;
            background: var(--traffic-panel-2) !important;
            border: 1px solid var(--traffic-border) !important;
            border-radius: 8px;
        }

        .journey-node {
            min-width: 0;
            min-height: 104px;
            height: 100%;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 6px;
            padding: 14px 10px;
            border: 1px solid #5b7188;
            border-radius: 10px;
            background: #14283C;
            text-align: center;
            box-sizing: border-box;
        }
        .journey-node.completed {
            border-color: #2DD4BF;
            background: #123A3A;
        }
        .journey-node.active {
            border: 2px solid #A855F7;
            background: #7136A8;
            box-shadow: 0 7px 18px rgba(113, 54, 168, 0.28);
        }
        .journey-node.pending {
            border-color: #3E566C;
            background: #101F30;
        }
        .journey-marker {
            width: 28px;
            height: 28px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 50%;
            border: 1px solid currentColor;
            color: #FFFFFF;
            font-size: 0.82rem;
            font-weight: 800;
        }
        .journey-junction {
            color: #FFFFFF;
            font-size: 0.92rem;
            font-weight: 750;
            overflow-wrap: anywhere;
        }
        .journey-stage {
            color: #DCE6F0;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0;
        }

        .signal-board {
            max-width: 760px;
            margin: 1rem auto;
            gap: 0.75rem;
        }
        .signal-arm, .signal-center {
            background: var(--traffic-panel-2) !important;
            border: 1px solid var(--traffic-border) !important;
            border-radius: 8px;
        }

        @media (max-width: 900px) {
            .main .block-container { padding: 1rem 1rem 2.5rem !important; }
            [data-testid="stHorizontalBlock"] { gap: 0.65rem; }
            [data-testid="stMetric"] { min-height: 116px; }
            .stTabs [data-baseweb="tab-list"],
            [data-testid="stTabs"] [role="tablist"] {
                gap: 12px;
                padding: 0.1rem 0 0.65rem;
            }
            .stTabs [data-baseweb="tab"],
            [data-testid="stTabs"] button {
                height: 46px;
                min-height: 46px;
                padding: 12px 18px;
                font-size: 0.86rem;
            }
        }
        @media (max-width: 700px) {
            .main .block-container { padding: 0.75rem 0.65rem 2rem !important; }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
                gap: 0.65rem;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                flex: 1 1 calc(50% - 0.65rem) !important;
                min-width: calc(50% - 0.65rem) !important;
            }
            [data-testid="stMetric"] { min-height: 112px; padding: 0.85rem; }
            [data-testid="stMetricLabel"] { min-height: 2rem; }
            [data-testid="stVegaLiteChart"],
            [data-testid="stArrowVegaLiteChart"],
            [data-testid="stPlotlyChart"] { min-height: 220px; }
        }
        @media (max-width: 430px) {
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                flex-basis: 100% !important;
                min-width: 100% !important;
            }
            .stTabs [data-baseweb="tab-list"],
            [data-testid="stTabs"] [role="tablist"] { gap: 12px; }
            .stTabs [data-baseweb="tab"],
            [data-testid="stTabs"] button { padding: 12px 18px; }
            [data-testid="stMetric"] { min-height: 104px; }
            [data-testid="stTitle"] h1,
            .stTitle h1,
            h1 { font-size: 1.55rem; }
        }

        /* Final navigation-tab override: style the clickable BaseWeb tab elements. */
        .stTabs [data-baseweb="tab-list"] {
            display: flex !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 10px !important;
            width: 100% !important;
            max-width: 100% !important;
            overflow-x: auto !important;
            overflow-y: hidden !important;
            background: transparent !important;
            border: 0 !important;
            border-bottom: 0 !important;
        }
        .stTabs [data-baseweb="tab"],
        .stTabs [role="tab"] {
            flex: 0 0 auto !important;
            height: 48px !important;
            min-height: 48px !important;
            margin: 0 !important;
            padding: 12px 16px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: #14283C !important;
            color: #FFFFFF !important;
            border: 1px solid #6B7F95 !important;
            border-bottom: 1px solid #6B7F95 !important;
            border-radius: 10px !important;
            box-shadow: none !important;
            white-space: nowrap !important;
            font-size: 0.88rem !important;
            font-weight: 700 !important;
            line-height: 1.2 !important;
            transition: background-color 160ms ease, border-color 160ms ease,
                        transform 160ms ease, box-shadow 160ms ease !important;
        }
        .stTabs [data-baseweb="tab"][aria-selected="false"]:hover,
        .stTabs [role="tab"][aria-selected="false"]:hover {
            background: #1A3550 !important;
            border-color: #A855F7 !important;
            transform: translateY(-1px);
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"],
        .stTabs [role="tab"][aria-selected="true"] {
            background: #7136A8 !important;
            color: #FFFFFF !important;
            border: 1px solid #A855F7 !important;
            border-bottom: 1px solid #A855F7 !important;
            border-radius: 10px !important;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"]:hover,
        .stTabs [role="tab"][aria-selected="true"]:hover {
            background: #7D43B3 !important;
            border-color: #C084FC !important;
        }
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"],
        .stTabs [role="tab"]::after,
        .stTabs [data-baseweb="tab"]::after {
            display: none !important;
            height: 0 !important;
            opacity: 0 !important;
        }

        [data-testid="stDataFrame"],
        [data-testid="stTable"],
        [data-testid="stVegaLiteChart"],
        [data-testid="stArrowVegaLiteChart"],
        [data-testid="stPlotlyChart"],
        [data-testid="stImage"] {
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
            overflow-x: auto;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("🚦 AI Automated Traffic Signal Management System")
    st.caption(
        "Video-based traffic monitoring and simulated adaptive signals. Green indicates an "
        "active phase; yellow and all-red are safety-clearance phases. This system does not "
        "control physical traffic lights."
    )

    # ---- Sidebar Configuration ----
    with st.sidebar:
        st.header("System Settings")
        with st.expander("Video and Junction Settings", expanded=True):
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
                    st.warning(
                        "No .mp4 files found in data/sample_videos/. Please upload one."
                    )
            else:
                uploaded = st.file_uploader(
                    "Upload an .mp4 traffic clip", type=["mp4"]
                )
                if uploaded is not None:
                    if (
                        st.session_state.uploaded_file_name != uploaded.name
                        or st.session_state.uploaded_temp_path is None
                        or not Path(str(st.session_state.uploaded_temp_path)).exists()
                    ):
                        tmp_file = tempfile.NamedTemporaryFile(
                            delete=False, suffix=".mp4"
                        )
                        tmp_file.write(uploaded.read())
                        tmp_file.close()
                        st.session_state.uploaded_temp_path = tmp_file.name
                        st.session_state.uploaded_file_name = uploaded.name
                    selected_video_path = Path(
                        str(st.session_state.uploaded_temp_path)
                    )

        with st.expander("Vehicle Detection Settings"):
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
                format_func=lambda s: (
                    f"{s}px ({'Higher Accuracy' if s == 640 else 'Faster CPU FPS'})"
                ),
            )
            frame_skip = st.slider(
                "Frame Skip (CPU Speedup)",
                min_value=1,
                max_value=6,
                value=int(video_cfg.get("frame_skip", 2)),
                step=1,
            )

        with st.expander("Signal Timing Settings"):
            signal_mode = st.selectbox(
                "Signal Control Mode",
                options=["adaptive", "fixed"],
                format_func=lambda m: (
                    "AI Adaptive (PCU Density)"
                    if m == "adaptive"
                    else "Fixed Timer (Baseline)"
                ),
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

        with st.expander("Simulation Settings"):
            time_scale = st.slider(
                "Simulation Speed Multiplier",
                min_value=1.0,
                max_value=15.0,
                value=6.0,
                step=1.0,
                help=(
                    "1.0 = real-time video speed; higher values speed up signal cycle "
                    "transitions on short clips."
                ),
            )
            max_frames_limit = st.number_input(
                "Max Frames to Process (0 = full video)",
                min_value=0,
                max_value=5000,
                value=120,
                step=30,
            )

        with st.expander("Emergency Detection Settings"):
            st.caption(
                f"Custom model weights: {ambulance_cfg.get('model_path', 'models/ambulance_yolov8.pt')}"
            )
            st.caption(
                f"Confirmation: {int(ambulance_cfg.get('confirmation_frames', 3))} "
                "consecutive frames; lane assignment must be unambiguous."
            )
            st.caption(
                "Emergency priority is requested only from a confirmed custom-model "
                "detection with a valid lane."
            )
            if ambulance_model.model is None:
                st.warning(
                    "Ambulance detection is not configured. Please prepare and train the "
                    "custom model."
                )
            else:
                st.success("Custom ambulance model is available.")

    section_names = [
        "Overview",
        "Vehicle Detection",
        "Emergency Vehicle Monitoring",
        "Smart Signal Control",
        "Congestion Prediction",
        "Multi-Junction Coordination",
        "Performance Experiment",
    ]
    section_tabs = dict(
        zip(
            (
                "overview",
                "detection",
                "emergency",
                "signal",
                "forecast",
                "coordination",
                "performance",
            ),
            st.tabs(section_names),
        )
    )

    with section_tabs["overview"]:
        st.subheader("Network overview")
        st.caption(
            "PCU (passenger-car units) expresses mixed traffic demand as equivalent car units. "
            "Adaptive green time changes with lane demand."
        )
        kpi_cols = st.columns(4)
        kpi_slots = [col.empty() for col in kpi_cols]
        junction_cards_slot = st.empty()
        initial_summary_rows = build_junction_summary_rows(
            available_junction_ids,
            st.session_state.latest_junction_observations,
            datetime.now(timezone.utc),
            stale_after_seconds,
        )
        _render_kpis(kpi_slots, initial_summary_rows, len(available_junction_ids))
        _render_junction_cards(initial_summary_rows, junction_cards_slot)
        st.info(
            f"System: **{'Ready to analyze' if selected_video_path else 'Waiting for video'}** · "
            f"Current junction: **{selected_junction_id}** · "
            f"Vehicle model: **Configured; loads when simulation starts** · "
            f"Ambulance model: **{'Available' if ambulance_model.model is not None else 'Unavailable'}**"
        )
        selected_observation = st.session_state.latest_junction_observations.get(
            selected_junction_id
        )
        selected_analysis = (
            selected_observation.get("analysis")
            if isinstance(selected_observation, dict)
            else None
        )
        current_signal = (
            selected_analysis.signal_snapshot
            if isinstance(selected_analysis, FrameTrafficAnalysis)
            else None
        )
        active_signal = (
            f"{current_signal.active_lane} — {current_signal.phase}"
            if current_signal is not None
            else "Unavailable"
        )
        confirmed_tracks = {
            (record.get("run_id"), record.get("track_id"))
            for record in st.session_state.ambulance_event_records
            if record.get("junction_id") == selected_junction_id
            and record.get("detection_status") == "CONFIRMED"
            and record.get("track_id") is not None
        }
        st.caption(
            f"Active signal lane: **{active_signal}** · "
            f"Confirmed ambulance tracks this session: **{len(confirmed_tracks)}** · "
            f"Control mode: **{signal_mode.title()}**"
        )
        st.caption(
            "Vehicle counts and PCU are shown only when video observations are available. "
            "No sample metrics are substituted for missing data."
        )

    with section_tabs["detection"]:
        st.subheader("Traffic video and vehicle detections")
        st.caption(
            "Bounding boxes show model detections in the current frame. PCU is equivalent "
            "traffic demand expressed in passenger-car units."
        )
        detection_top = st.columns([2.15, 1], gap="medium")
        video_slot = detection_top[0].empty()
        detection_top[1].markdown("#### Vehicle types detected")
        vehicle_counts_slot = detection_top[1].empty()

        st.subheader("Lane-wise vehicle counts and PCU")
        detection_bottom = st.columns([1.25, 1], gap="medium")
        table_slot = detection_bottom[0].empty()
        pcu_chart_slot = detection_bottom[1].empty()

    with section_tabs["emergency"]:
        st.subheader("Ambulance detection and emergency priority")
        st.caption(
            "A dedicated ambulance-class model is required. Confidence must meet the configured "
            "threshold across consecutive frames, and the vehicle must map to exactly one lane."
        )
        emergency_columns = st.columns([1, 1.15], gap="medium")
        emergency_columns[0].markdown("#### Detection and priority status")
        ambulance_status_slot = emergency_columns[0].empty()
        emergency_columns[1].markdown("#### Signal safety and emergency events")
        emergency_status_slot = emergency_columns[1].empty()
        emergency_events_slot = emergency_columns[1].empty()

    with section_tabs["signal"]:
        st.subheader("Signal control")
        st.caption(
            "Adaptive signals adjust green time to traffic demand. Yellow and all-red phases "
            "remain in place before a conflicting lane receives green."
        )
        signal_columns = st.columns([1.25, 1], gap="medium")
        signal_columns[0].markdown("#### Live signal states")
        signal_slot = signal_columns[0].empty()
        signal_columns[1].markdown("#### Signal history")
        history_slot = signal_columns[1].empty()
        decision_slot = st.empty()

        st.subheader("Traffic fairness monitoring")
        fairness_junction = st.selectbox(
            "Fairness junction",
            options=available_junction_ids,
            index=(
                available_junction_ids.index(selected_junction_id)
                if selected_junction_id in available_junction_ids
                else 0
            ),
            key="fairness_junction_selector",
        )
        fairness_observation = st.session_state.latest_junction_observations.get(
            fairness_junction
        )
        fairness_analysis = (
            fairness_observation.get("analysis")
            if isinstance(fairness_observation, dict)
            else None
        )
        fairness_snapshot = (
            fairness_analysis.signal_snapshot
            if isinstance(fairness_analysis, FrameTrafficAnalysis)
            else None
        )
        fairness_rows = build_fairness_monitoring_rows(
            fairness_snapshot,
            st.session_state.cycle_history,
            str(fairness_junction),
        )
        if fairness_rows:
            fairness_df = pd.DataFrame(fairness_rows)
            longest_wait_rows = fairness_df[fairness_df["Longest waiting lane"] == "YES"]
            if not longest_wait_rows.empty:
                longest_lane = longest_wait_rows.iloc[0]["Lane"]
                longest_skipped = int(longest_wait_rows.iloc[0]["Skipped cycles"])
                st.warning(
                    f"Longest skipped-cycle wait: **{longest_lane}** at **{longest_skipped}** skipped cycles."
                )
            else:
                st.info("No lane is currently identified as having an anti-starvation wait.")
            st.dataframe(fairness_df, width="stretch", hide_index=True)

            intervention_count = count_anti_starvation_interventions(
                st.session_state.cycle_history,
                str(fairness_junction),
            )
            st.caption(
                f"Anti-starvation interventions recorded: **{intervention_count}**. "
                "This count uses controller cycle reasons containing 'Starvation Prevention'; "
                "it is not a simulated fairness score."
            )
        else:
            st.info("Fairness monitoring is unavailable until a fresh signal snapshot is available.")

        st.subheader("Decision history — all three junctions")
        decision_history_records = [
            record
            for record in st.session_state.cycle_history
            if record.get("junction_id") in ("JUNCTION-1", "JUNCTION-2", "JUNCTION-3")
        ]
        if decision_history_records:
            st.dataframe(
                pd.DataFrame(decision_history_records).rename(
                    columns={
                        "timestamp": "Timestamp (UTC)",
                        "junction_id": "Junction",
                        "Green Lane": "Green lane",
                        "Duration (s)": "Allocated green (s)",
                        "lane_pcu": "PCU demand",
                        "Reason": "Selection reason",
                        "mode": "Mode",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Decision history is unavailable until signal cycles are recorded.")

    with section_tabs["forecast"]:
        st.subheader("Congestion prediction")
        st.caption(
            "Forecasts use timestamp-based linear trend forecasting from previous PCU observations; "
            "they estimate demand and do not control signals."
        )

    with section_tabs["coordination"]:
        st.subheader("Three-junction coordination")
        st.caption(
            "Downstream congestion can limit upstream green allocation. Missing or stale "
            "junction data is reported as unavailable."
        )

    with section_tabs["performance"]:
        st.subheader("Fixed versus adaptive performance")
        st.caption(
            "Both controllers replay the same video observations. Scheduled green allocation and "
            "red-delay values are simulation estimates, not measured road performance."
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
        st.session_state.ambulance_event_records = []
        st.session_state.last_ambulance_event_key = None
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
        corridor_route = st.session_state.green_corridor_route
        if isinstance(corridor_route, dict) and corridor_route.get("status") == "ACTIVE":
            current_junction = corridor_route.get("current_junction_id")
            corridor_source = str(corridor_route.get("source", "demo"))
            if current_junction == selected_junction_id:
                junction_ids = list(corridor_route.get("junction_ids", []))
                lane_names = list(corridor_route.get("lane_names", []))
                try:
                    lane_index = junction_ids.index(selected_junction_id)
                    corridor_lane = lane_names[lane_index]
                    analyzer.emergency_enabled = True
                    analyzer.emergency_provider = _GreenCorridorProvider(
                        route_id=str(corridor_route["route_id"]),
                        junction_id=selected_junction_id,
                        lane_name=corridor_lane,
                        source=corridor_source,
                    )
                except (ValueError, IndexError, KeyError):
                    analyzer.emergency_enabled = False
                    analyzer.emergency_provider = None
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
            ambulance_status = analysis.ambulance_status
            telemetry_row["ambulance_model_status"] = (
                "AVAILABLE"
                if ambulance_status and ambulance_status.model_available
                else "UNAVAILABLE"
                if ambulance_status
                else "DISABLED"
            )
            telemetry_row["ambulance_detection_status"] = (
                ambulance_status.state if ambulance_status else "DISABLED"
            )
            telemetry_row["ambulance_confidence"] = (
                ambulance_status.confidence if ambulance_status else None
            )
            telemetry_row["ambulance_lane"] = (
                ambulance_status.lane_name if ambulance_status else None
            )
            telemetry_row["ambulance_track_id"] = (
                ambulance_status.track_id if ambulance_status else None
            )
            telemetry_row["ambulance_confirmation_frames"] = (
                f"{ambulance_status.consecutive_frames}/"
                f"{ambulance_status.required_frames}"
                if ambulance_status
                else None
            )
            telemetry_row["emergency_request_state"] = _ambulance_signal_state(
                ambulance_status,
                snap,
                analysis.emergency_status,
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
            if ambulance_status is not None and ambulance_status.model_available:
                emergency_state = _ambulance_signal_state(
                    ambulance_status,
                    snap,
                    analysis.emergency_status,
                )
                event_key = (
                    analysis_junction_id,
                    ambulance_status.state,
                    ambulance_status.track_id,
                    ambulance_status.lane_name,
                    emergency_state,
                    snap.phase if snap is not None else None,
                )
                if event_key != st.session_state.last_ambulance_event_key:
                    ambulance_event = {
                        "timestamp": observed_at.isoformat(),
                        "junction_id": analysis_junction_id,
                        "detection_status": ambulance_status.state,
                        "emergency_status": emergency_state,
                        "priority_lane": ambulance_status.lane_name,
                        "signal_phase": snap.phase if snap is not None else "Unavailable",
                        "confidence": ambulance_status.confidence,
                        "track_id": ambulance_status.track_id,
                        "consecutive_frames": ambulance_status.consecutive_frames,
                        "required_frames": ambulance_status.required_frames,
                        "source": "ai_ambulance_detection",
                        "run_id": run_id,
                    }
                    st.session_state.ambulance_event_records.append(ambulance_event)
                    st.session_state.last_ambulance_event_key = event_key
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
            _render_junction_cards(summary_rows, junction_cards_slot)
            video_slot.image(
                frame_rgb,
                caption=(
                    f"Frame {event.frame_index} · Processing speed "
                    f"{event.processing_fps:.1f} frames/s"
                ),
                width="stretch",
            )
            vehicle_counts_slot.dataframe(
                pd.DataFrame(
                    [
                        {"Vehicle type": name.title(), "Detected": count}
                        for name, count in analysis.detection_result.counts_by_class.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            _render_signal_board(signal_slot, snap)
            lane_density_map = {
                lane_name: density
                for lane_name, density in analysis.lane_densities.items()
            }
            _render_decision_explanation(decision_slot, snap, lane_density_map)
            _render_emergency_status(emergency_status_slot, analysis)
            _render_emergency_events(
                emergency_events_slot, st.session_state.emergency_event_records
            )
            _render_ambulance_monitoring(
                ambulance_status_slot,
                ambulance_model,
                ambulance_status,
                snap,
                analysis_junction_id,
                st.session_state.ambulance_event_records,
                analysis.emergency_status,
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
        _render_junction_cards(summary_rows, junction_cards_slot)
        video_slot.image(st.session_state.last_frame_rgb, width="stretch")
        vehicle_counts_slot.dataframe(
            pd.DataFrame(
                [
                    {"Vehicle type": name.title(), "Detected": count}
                    for name, count in analysis.detection_result.counts_by_class.items()
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        _render_signal_board(signal_slot, analysis.signal_snapshot)
        lane_density_map = {
            lane_name: density
            for lane_name, density in analysis.lane_densities.items()
        }
        _render_decision_explanation(
            decision_slot,
            analysis.signal_snapshot,
            lane_density_map,
        )
        _render_emergency_status(emergency_status_slot, analysis)
        _render_emergency_events(
            emergency_events_slot, st.session_state.emergency_event_records
        )
        _render_ambulance_monitoring(
            ambulance_status_slot,
            ambulance_model,
            analysis.ambulance_status,
            analysis.signal_snapshot,
            analysis.junction_id or selected_junction_id,
            st.session_state.ambulance_event_records,
            analysis.emergency_status,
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
        _render_decision_explanation(decision_slot, None, None)
        video_slot.info(
            "Select a sample `.mp4` or upload a traffic video in the sidebar, then click **▶ Start Simulation**."
        )
        vehicle_counts_slot.info("Vehicle type counts will appear after analysis starts.")
        table_slot.info("Lane counts and PCU values will appear after analysis starts.")
        _render_ambulance_monitoring(
            ambulance_status_slot,
            ambulance_model,
            None,
            None,
            selected_junction_id,
            st.session_state.ambulance_event_records,
        )

    _render_analytics_dashboard(
        cfg=cfg,
        junction_ids=available_junction_ids,
        stale_after_seconds=stale_after_seconds,
        sections=section_tabs,
        selected_junction_id=selected_junction_id,
    )
    with section_tabs["performance"]:
        _render_fixed_adaptive_experiment(
            cfg=cfg,
            selected_video_path=selected_video_path,
            junction_id=selected_junction_id,
            confidence=confidence,
            imgsz=imgsz,
            frame_skip=frame_skip,
            min_green=min_green,
            max_green=max_green,
            seconds_per_pcu=seconds_per_pcu,
            time_scale=time_scale,
            max_frames_limit=int(max_frames_limit),
            video_cfg=video_cfg,
            emergency_cfg=emergency_cfg,
            stale_after_seconds=stale_after_seconds,
        )


if __name__ == "__main__":
    main()
