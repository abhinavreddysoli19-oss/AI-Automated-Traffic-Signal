"""Stage 5: Integrated Streamlit Dashboard for the AI Traffic Signal System."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.density_estimator import DensityEstimator
from src.detector import VehicleDetector
from src.congestion_predictor import CongestionPredictor
from src.lane_counter import LaneCounter
from src.signal_controller import SignalController, SignalSnapshot
from src.traffic_analyzer import (
    FrameTrafficAnalysis,
    TrafficAnalyzer,
    build_lane_table_rows,
    save_analysis_log,
    stream_video_analysis,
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
        "saved_log_path": None,
        "uploaded_temp_path": None,
        "uploaded_file_name": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_kpis(
    kpi_cols: list[object],
    analysis: FrameTrafficAnalysis,
) -> None:
    """Populate the top 4 KPI metric cards from the latest FrameTrafficAnalysis."""
    snap = analysis.signal_snapshot
    total_pcu = round(sum(d.pcu_score for d in analysis.lane_densities.values()), 1)
    busiest = analysis.busiest_lane

    if snap is not None:
        phase_label = "ALL RED" if snap.phase == "ALL_RED" else snap.active_lane
        kpi_cols[0].metric(
            label="Active Signal Phase",
            value=phase_label,
            delta=f"{snap.phase} • {snap.remaining_seconds:.1f}s left",
        )
    else:
        kpi_cols[0].metric(label="Active Signal Phase", value="N/A")

    cls_counts = analysis.detection_result.counts_by_class
    kpi_cols[1].metric(
        label="Vehicles in Frame",
        value=analysis.detection_result.total_count,
        delta=(
            f"C:{cls_counts.get('car', 0)} M:{cls_counts.get('motorcycle', 0)} "
            f"B:{cls_counts.get('bus', 0)} T:{cls_counts.get('truck', 0)}"
        ),
    )
    kpi_cols[2].metric(
        label="Intersection PCU Load",
        value=f"{total_pcu:.1f}",
        delta=f"Cycle {snap.cycle_count}" if snap else None,
    )
    if busiest is not None:
        kpi_cols[3].metric(
            label="Busiest Lane",
            value=busiest.lane_name,
            delta=f"{busiest.density_level} (PCU {busiest.pcu_score:.1f})",
        )
    else:
        kpi_cols[3].metric(label="Busiest Lane", value="N/A")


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
    """Display timestamped emergency records for the current simulation."""
    if records:
        container.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
    else:
        container.caption("No emergency events recorded.")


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
            junction_id=str(prediction_cfg.get("junction_id", emergency_cfg.get("junction_id", "JUNCTION-1"))),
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
    junction_configs = cfg.get("junctions")
    available_junction_ids = (
        list(junction_configs.keys())
        if isinstance(junction_configs, dict) and junction_configs
        else [str(emergency_cfg.get("junction_id", "JUNCTION-1"))]
    )

    st.title("🚦 AI Automated Traffic Signal Management System")
    st.caption(
        "Real-time YOLOv8n vehicle detection, Indian PCU lane density estimation, "
        "and adaptive traffic signal control. Ambulance priority requires an external "
        "validated input; YOLOv8n does not detect ambulances."
    )

    # ---- Sidebar Configuration ----
    with st.sidebar:
        st.header("Video & System Controls")
        selected_junction_id = st.selectbox(
            "Configured Junction",
            options=available_junction_ids,
            index=0,
            help="The selected junction owns independent observations and signal state.",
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
    btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.0, 3.8])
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

    # ---- Placeholders for Live Updates ----
    kpi_cols = st.columns(4)
    kpi_slots = [col.empty() for col in kpi_cols]

    left_col, right_col = st.columns([1.65, 1.0])
    with left_col:
        st.subheader("Live Detection & Lane Feed")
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
        st.subheader("Live Lane PCU Load")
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
        last_recorded_cycle = 0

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
            frame_rgb = cv2.cvtColor(event.annotated_frame, cv2.COLOR_BGR2RGB)
            st.session_state.last_frame_rgb = frame_rgb
            st.session_state.last_analysis = analysis

            snap = analysis.signal_snapshot
            if snap is not None and snap.phase == "GREEN" and snap.cycle_count > last_recorded_cycle:
                last_recorded_cycle = snap.cycle_count
                st.session_state.cycle_history.append(
                    {
                        "Cycle": snap.cycle_count,
                        "Green Lane": snap.active_lane,
                        "Duration (s)": snap.assigned_green_seconds,
                        "Reason": snap.selection_reason,
                    }
                )

            telemetry_row: dict[str, object] = {
                "frame": event.frame_index,
                "junction_id": analysis.junction_id,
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
            st.session_state.telemetry_records.append(telemetry_row)
            st.session_state.emergency_event_records.extend(
                event.to_record() for event in (analysis.emergency_events or [])
            )
            for lane_name, forecast in analysis.lane_forecasts.items():
                telemetry_row[f"{lane_name}_forecast_status"] = forecast.status
                telemetry_row[f"{lane_name}_predicted_pcu"] = forecast.predicted_pcu
                telemetry_row[f"{lane_name}_forecast_horizon_s"] = forecast.horizon_seconds
            st.session_state.forecast_evaluation_records.extend(
                evaluation.to_record() for evaluation in analysis.forecast_evaluations
            )

            # Update UI placeholders
            _render_kpis(kpi_slots, analysis)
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
        _render_kpis(kpi_slots, analysis)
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


if __name__ == "__main__":
    main()
