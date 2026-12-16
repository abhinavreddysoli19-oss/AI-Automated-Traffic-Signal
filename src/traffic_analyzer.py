"""Integrated Stage 3 pipeline: YOLO detection + lane counting + PCU density."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Iterator

import cv2
import numpy as np
import pandas as pd

from src.density_estimator import DensityEstimator, LaneDensity
from src.ambulance_detector import AmbulanceDetector, AmbulanceFrameStatus
from src.detector import Detection, DetectionResult, VehicleDetector
from src.emergency_detection import (
    EmergencyEvent,
    EmergencySignal,
    EmergencySignalProvider,
)
from src.lane_counter import LaneCounter, LaneStats
from src.congestion_predictor import (
    CongestionPredictor,
    ForecastEvaluation,
    LaneForecast,
)
from src.signal_controller import SignalController, SignalSnapshot, draw_signal_panel
from src.utils import draw_hud_panel, load_config, resize_frame


@dataclass
class FrameTrafficAnalysis:
    """Complete detection, per-lane counts, density, and optional signal state."""

    detection_result: DetectionResult
    lane_stats: dict[str, LaneStats]
    unassigned_detections: list[Detection]
    lane_densities: dict[str, LaneDensity]
    busiest_lane: LaneDensity | None
    signal_snapshot: SignalSnapshot | None = None
    emergency_status: str = "DISABLED"
    emergency_source: str = "none"
    emergency_priority_lane: str | None = None
    emergency_events: list[EmergencyEvent] = field(default_factory=list)
    lane_forecasts: dict[str, LaneForecast] = field(default_factory=dict)
    forecast_evaluations: list[ForecastEvaluation] = field(default_factory=list)
    junction_id: str | None = None
    coordination: dict[str, object] = field(default_factory=dict)
    communication_status: str = "LEGACY_SINGLE_JUNCTION"
    ambulance_status: AmbulanceFrameStatus | None = None


class TrafficAnalyzer:
    """Combines VehicleDetector, LaneCounter, DensityEstimator, and optional SignalController."""

    def __init__(
        self,
        detector: VehicleDetector,
        lane_counter: LaneCounter,
        density_estimator: DensityEstimator,
        signal_controller: SignalController | None = None,
        emergency_enabled: bool = False,
        emergency_provider: EmergencySignalProvider | None = None,
        congestion_predictor: CongestionPredictor | None = None,
        predictor: CongestionPredictor | None = None,
        junction_id: str | None = None,
        ambulance_detector: AmbulanceDetector | None = None,
        ambulance_priority_enabled: bool = True,
    ) -> None:
        self.congestion_predictor = congestion_predictor or predictor
        component_junction_ids: list[str] = []
        for component_id in (
            junction_id,
            signal_controller.junction_id if signal_controller is not None else None,
            (
                self.congestion_predictor.junction_id
                if self.congestion_predictor is not None
                else None
            ),
        ):
            if component_id is None:
                continue
            if not isinstance(component_id, str) or not component_id.strip():
                raise ValueError("Junction ID must be a non-empty string.")
            component_junction_ids.append(component_id.strip())
        if len(set(component_junction_ids)) > 1:
            raise ValueError(
                "Traffic analyzer, signal controller, and predictor junction IDs must match."
            )

        self.detector = detector
        self.lane_counter = lane_counter
        self.density_estimator = density_estimator
        self.signal_controller = signal_controller
        self.emergency_enabled = bool(emergency_enabled)
        self.emergency_provider = emergency_provider
        self.ambulance_detector = ambulance_detector
        self.ambulance_priority_enabled = bool(ambulance_priority_enabled)
        self._ai_request_active = False
        self._ai_request_track_id: int | None = None
        self._ai_suppressed_track_ids: set[int] = set()
        self.junction_id = component_junction_ids[0] if component_junction_ids else None
        self.emergency_events: list[EmergencyEvent] = []

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "config/settings.yaml",
        signal_controller: SignalController | None = None,
    ) -> TrafficAnalyzer:
        """Build a TrafficAnalyzer using settings from YAML config."""
        cfg = load_config(config_path)
        emergency_cfg = cfg.get("emergency", {})
        ambulance_cfg = cfg.get("ambulance", {})
        prediction_cfg = cfg.get("prediction", {})
        density_estimator = DensityEstimator.from_config(config_path)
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
        return cls(
            detector=VehicleDetector.from_config(config_path),
            lane_counter=LaneCounter.from_config(config_path),
            density_estimator=density_estimator,
            signal_controller=signal_controller,
            emergency_enabled=bool(emergency_cfg.get("enabled", False)),
            congestion_predictor=congestion_predictor,
            ambulance_detector=(
                AmbulanceDetector(
                    model_path=ambulance_cfg.get(
                        "model_path", "models/ambulance_yolov8.pt"
                    ),
                    confidence_threshold=float(
                        ambulance_cfg.get("confidence_threshold", 0.55)
                    ),
                    confirmation_frames=int(
                        ambulance_cfg.get("confirmation_frames", 3)
                    ),
                    stale_frames=int(ambulance_cfg.get("stale_frames", 5)),
                    device=str(ambulance_cfg.get("device", "cpu")),
                    iou_threshold=float(ambulance_cfg.get("iou_threshold", 0.30)),
                )
                if bool(ambulance_cfg.get("enabled", True))
                else None
            ),
            ambulance_priority_enabled=bool(
                ambulance_cfg.get("priority_enabled", True)
            ),
        )

    def analyze_frame(
        self,
        frame: np.ndarray,
        elapsed_seconds: float = 0.0,
        emergency_input: EmergencySignal | None = None,
        observed_at: datetime | None = None,
    ) -> FrameTrafficAnalysis:
        """Run detection, lane mapping, PCU density, and optional signal step."""
        detection_result = self.detector.detect(frame)
        lane_stats, unassigned = self.lane_counter.assign_detections(
            detection_result, frame.shape
        )
        lane_densities = self.density_estimator.estimate_all(lane_stats)
        busiest_lane = self.density_estimator.get_busiest_lane(lane_densities)
        ambulance_status = (
            self.ambulance_detector.detect(frame, self.lane_counter)
            if self.ambulance_detector is not None
            else None
        )
        if ambulance_status is not None:
            visible_track_ids = {
                detection.track_id for detection in ambulance_status.detections
            }
            if ambulance_status.track_id is not None:
                visible_track_ids.add(ambulance_status.track_id)
            self._ai_suppressed_track_ids.intersection_update(visible_track_ids)
        lane_forecasts: dict[str, LaneForecast] = {}
        forecast_evaluations: list[ForecastEvaluation] = []
        if self.congestion_predictor is not None:
            lane_forecasts, forecast_evaluations = self.congestion_predictor.observe_and_predict(
                lane_densities,
                observed_at or datetime.now(timezone.utc),
            )
        if (
            self.emergency_enabled
            and emergency_input is None
            and self.emergency_provider is not None
        ):
            emergency_input = self.emergency_provider.get_signal()

        if (
            emergency_input is None
            and ambulance_status is not None
            and ambulance_status.model_available
            and self.ambulance_priority_enabled
        ):
            if (
                ambulance_status.request_active
                and ambulance_status.lane_name
                and ambulance_status.track_id
                not in self._ai_suppressed_track_ids
            ):
                emergency_input = EmergencySignal(
                    active=True,
                    lane_name=ambulance_status.lane_name,
                    source="ai_ambulance_detection",
                    timestamp=observed_at or datetime.now(timezone.utc),
                    junction_id=self.junction_id,
                )
                self._ai_request_active = True
                self._ai_request_track_id = ambulance_status.track_id
            elif self._ai_request_active:
                emergency_input = EmergencySignal(
                    active=False,
                    source="ai_ambulance_detection",
                    timestamp=observed_at or datetime.now(timezone.utc),
                    junction_id=self.junction_id,
                )
                self._ai_request_active = False
                self._ai_request_track_id = None

        emergency_status = "DISABLED"
        emergency_source = "none"
        emergency_priority_lane: str | None = None
        new_emergency_events: list[EmergencyEvent] = []
        if self.signal_controller is not None:
            is_ai_ambulance_input = (
                isinstance(emergency_input, EmergencySignal)
                and emergency_input.source == "ai_ambulance_detection"
            )
            if self.emergency_enabled or (
                is_ai_ambulance_input and self.ambulance_priority_enabled
            ):
                signal_snapshot = self.signal_controller.step(
                    elapsed_seconds, lane_densities, emergency_input=emergency_input
                )
                emergency_status = signal_snapshot.emergency_status
                emergency_priority_lane = signal_snapshot.emergency_lane
                emergency_source = signal_snapshot.emergency_source
                if isinstance(emergency_input, EmergencySignal):
                    emergency_source = emergency_input.source
                    if emergency_input.active and emergency_input.source == "demo":
                        emergency_status = (
                            "DEMO ONLY"
                            if signal_snapshot.emergency_status == "ACTIVE"
                            else "DEMO INPUT REJECTED"
                        )
                elif emergency_input is None and self.emergency_provider is None:
                    emergency_status = (
                        "INPUT LOST — RECOVERING"
                        if signal_snapshot.emergency_status == "RECOVERING"
                        else "EXTERNAL INPUT NOT CONNECTED"
                    )
            else:
                signal_snapshot = self.signal_controller.step(
                    elapsed_seconds, lane_densities
                )
                if emergency_input is not None:
                    source = (
                        emergency_input.source
                        if isinstance(emergency_input, EmergencySignal)
                        else "unknown"
                    )
                    lane = (
                        emergency_input.lane_name
                        if isinstance(emergency_input, EmergencySignal)
                        else None
                    )
                    self.signal_controller.record_rejected_emergency(
                        "DISABLED",
                        "input_ignored_emergency_priority_disabled",
                        lane,
                        source,
                    )
                if (
                    ambulance_status is not None
                    and ambulance_status.state in ("CONFIRMED", "LANE_UNCERTAIN")
                ):
                    emergency_status = "AI PRIORITY DISABLED"
            new_emergency_events = self.signal_controller.drain_emergency_events()
            self.emergency_events.extend(new_emergency_events)
            if any(
                event.source == "ai_ambulance_detection"
                and event.status in ("TIMED_OUT", "REJECTED", "INVALID", "EXPIRED")
                for event in new_emergency_events
            ):
                if self._ai_request_track_id is not None:
                    self._ai_suppressed_track_ids.add(self._ai_request_track_id)
                self._ai_request_active = False
                self._ai_request_track_id = None
            if any(event.status == "LOST" for event in new_emergency_events):
                emergency_status = "INPUT LOST — RECOVERING"
            elif any(
                event.status in ("INVALID", "EXPIRED", "REJECTED")
                for event in new_emergency_events
            ):
                emergency_status = "INPUT REJECTED"
            elif (
                signal_snapshot.emergency_status != "RECOVERING"
                and any(event.status == "TIMED_OUT" for event in new_emergency_events)
            ):
                emergency_status = "TIMED OUT"
        else:
            signal_snapshot = None

        return FrameTrafficAnalysis(
            detection_result=detection_result,
            lane_stats=lane_stats,
            unassigned_detections=unassigned,
            lane_densities=lane_densities,
            busiest_lane=busiest_lane,
            signal_snapshot=signal_snapshot,
            emergency_status=emergency_status,
            emergency_source=emergency_source,
            emergency_priority_lane=emergency_priority_lane,
            emergency_events=new_emergency_events,
            lane_forecasts=lane_forecasts,
            forecast_evaluations=forecast_evaluations,
            junction_id=self.junction_id,
            ambulance_status=ambulance_status,
        )

    def annotate_frame(
        self,
        frame: np.ndarray,
        analysis: FrameTrafficAnalysis,
        frame_index: int | None = None,
    ) -> np.ndarray:
        """Render lane polygons, vehicle boxes, density badges, and compact HUD."""
        density_levels = {
            name: item.density_level for name, item in analysis.lane_densities.items()
        }
        pcu_scores = {name: item.pcu_score for name, item in analysis.lane_densities.items()}

        with_lanes = self.lane_counter.draw_lanes(
            frame,
            lane_stats=analysis.lane_stats,
            density_levels=density_levels,
            pcu_scores=pcu_scores,
        )
        annotated = self.detector.annotate_frame(
            with_lanes,
            analysis.detection_result,
            show_hud=False,
        )

        busiest_text = (
            f"Busiest: {analysis.busiest_lane.lane_name} "
            f"(PCU {analysis.busiest_lane.pcu_score:.1f}, {analysis.busiest_lane.density_level})"
            if analysis.busiest_lane is not None
            else "Busiest: N/A"
        )
        total_pcu = round(sum(pcu_scores.values()), 1)
        frame_tag = f" | Frame: {frame_index}" if frame_index is not None else ""
        hud_lines = [
            f"Total: {analysis.detection_result.total_count} veh | "
            f"In-Lanes PCU: {total_pcu:.1f}{frame_tag}",
            busiest_text,
        ]
        draw_hud_panel(annotated, hud_lines, origin=(14, 10))
        if analysis.signal_snapshot is not None:
            annotated = draw_signal_panel(annotated, analysis.signal_snapshot)
        if self.ambulance_detector is not None and analysis.ambulance_status is not None:
            annotated = self.ambulance_detector.annotate_frame(
                annotated,
                analysis.ambulance_status,
            )
        return annotated


@dataclass
class VideoFrameEvent:
    """Single processed video frame emitted by stream_video_analysis."""

    frame_index: int
    fps: float
    annotated_frame: np.ndarray
    analysis: FrameTrafficAnalysis
    processing_fps: float = 0.0
    observed_at: datetime | None = None
    elapsed_seconds: float = 0.0


def build_lane_table_rows(analysis: FrameTrafficAnalysis) -> list[dict[str, object]]:
    """Build tabular per-lane metrics suitable for dashboard display and logging."""
    snap = analysis.signal_snapshot
    rows: list[dict[str, object]] = []
    for lane_name, density in analysis.lane_densities.items():
        signal_state = snap.lane_states.get(lane_name, "N/A") if snap else "N/A"
        wait_turns = snap.skipped_cycles.get(lane_name, 0) if snap else 0
        counts = density.counts_by_class
        forecast = analysis.lane_forecasts.get(lane_name)
        rows.append(
            {
                "Lane": lane_name,
                "Signal": signal_state,
                "Vehicles": density.vehicle_count,
                "Cars": counts.get("car", 0),
                "Motorcycles": counts.get("motorcycle", 0),
                "Buses": counts.get("bus", 0),
                "Trucks": counts.get("truck", 0),
                "PCU Load": density.pcu_score,
                "Density": density.density_level,
                "Wait Turns": wait_turns,
                "Predicted PCU": forecast.predicted_pcu if forecast else None,
                "Predicted Density": (
                    forecast.predicted_density_level if forecast else None
                ),
                "Forecast Status": forecast.status if forecast else "disabled",
                "Forecast Horizon (s)": forecast.horizon_seconds if forecast else None,
            }
        )
    return rows


def save_analysis_log(
    records: list[dict[str, object]],
    output_dir: str | Path = "data/logs",
    filename_prefix: str = "traffic_run",
) -> Path:
    """Persist per-frame traffic and signal telemetry records to a timestamped CSV."""
    if not records:
        raise ValueError("Cannot save an empty analysis log.")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{filename_prefix}_{timestamp}.csv"
    pd.DataFrame(records).to_csv(out_path, index=False)
    return out_path


def stream_video_analysis(
    video_path: str | Path,
    analyzer: TrafficAnalyzer,
    resize_width: int | None = 960,
    frame_skip: int = 1,
    max_frames: int | None = None,
    signal_time_scale: float = 1.0,
    read_counter: dict[str, int] | None = None,
) -> Iterator[VideoFrameEvent]:
    """Yield annotated frames and Stage 2-4 analysis results from an .mp4 video."""
    source = Path(video_path)
    if not source.exists():
        raise FileNotFoundError(f"Video file not found: {source}")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file with OpenCV: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    effective_skip = max(1, int(frame_skip))
    step_seconds = (effective_skip / float(fps)) * max(0.1, float(signal_time_scale))
    frames_read = 0

    try:
        while True:
            if max_frames is not None and frames_read >= max_frames:
                break

            ok, frame = cap.read()
            if not ok:
                break

            frames_read += 1
            if read_counter is not None:
                read_counter["frames_read"] = frames_read

            if (frames_read - 1) % effective_skip != 0:
                continue

            t_start = time.perf_counter()
            resized = resize_frame(frame, resize_width)
            observed_at = datetime.now(timezone.utc)
            analysis = analyzer.analyze_frame(
                resized,
                elapsed_seconds=step_seconds,
                observed_at=observed_at,
            )
            annotated = analyzer.annotate_frame(resized, analysis, frame_index=frames_read)
            elapsed = max(1e-6, time.perf_counter() - t_start)
            yield VideoFrameEvent(
                frame_index=frames_read,
                fps=float(fps),
                annotated_frame=annotated,
                analysis=analysis,
                processing_fps=round(1.0 / elapsed, 2),
                observed_at=observed_at,
                elapsed_seconds=step_seconds,
            )
    finally:
        cap.release()


def analyze_video(
    video_path: str | Path,
    analyzer: TrafficAnalyzer,
    resize_width: int | None = 960,
    frame_skip: int = 1,
    display: bool = True,
    output_path: str | Path | None = None,
    max_frames: int | None = None,
    signal_time_scale: float = 1.0,
) -> dict[str, object]:
    """Run Stage 3/4 traffic analysis across an .mp4 video and optionally save/display."""
    effective_skip = max(1, int(frame_skip))
    writer: cv2.VideoWriter | None = None
    read_counter = {"frames_read": 0}

    frames_processed = 0
    lane_names = list(analyzer.lane_counter.lanes.keys())
    pcu_sums: dict[str, float] = {name: 0.0 for name in lane_names}
    count_sums: dict[str, int] = {name: 0 for name in lane_names}
    peak_pcu: dict[str, float] = {name: 0.0 for name in lane_names}
    last_levels: dict[str, str] = {name: "Low" for name in lane_names}
    green_history: list[tuple[int, str, float, str]] = []
    last_cycle_recorded = 0

    try:
        for event in stream_video_analysis(
            video_path=video_path,
            analyzer=analyzer,
            resize_width=resize_width,
            frame_skip=effective_skip,
            max_frames=max_frames,
            signal_time_scale=signal_time_scale,
            read_counter=read_counter,
        ):
            analysis = event.analysis
            annotated = event.annotated_frame

            frames_processed += 1
            for name, density in analysis.lane_densities.items():
                pcu_sums[name] += density.pcu_score
                count_sums[name] += density.vehicle_count
                peak_pcu[name] = max(peak_pcu[name], density.pcu_score)
                last_levels[name] = density.density_level

            if analysis.signal_snapshot is not None:
                snap = analysis.signal_snapshot
                if snap.phase == "GREEN" and snap.cycle_count > last_cycle_recorded:
                    last_cycle_recorded = snap.cycle_count
                    green_history.append(
                        (
                            snap.cycle_count,
                            snap.active_lane,
                            snap.assigned_green_seconds,
                            snap.selection_reason,
                        )
                    )

            if output_path is not None:
                if writer is None:
                    out_file = Path(output_path)
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    out_fps = max(1.0, event.fps / effective_skip)
                    writer = cv2.VideoWriter(str(out_file), fourcc, out_fps, (w, h))
                writer.write(annotated)

            if display:
                cv2.imshow("AI Traffic Signal - Live Analysis (Press Q to Quit)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    avg_pcu_by_lane = {
        name: round(pcu_sums[name] / frames_processed, 2) if frames_processed > 0 else 0.0
        for name in lane_names
    }
    avg_count_by_lane = {
        name: round(count_sums[name] / frames_processed, 2) if frames_processed > 0 else 0.0
        for name in lane_names
    }

    summary: dict[str, object] = {
        "frames_read": read_counter["frames_read"],
        "frames_processed": frames_processed,
        "avg_count_by_lane": avg_count_by_lane,
        "avg_pcu_by_lane": avg_pcu_by_lane,
        "peak_pcu_by_lane": {name: round(val, 2) for name, val in peak_pcu.items()},
        "final_density_levels": last_levels,
    }
    if analyzer.signal_controller is not None:
        final_snap = analyzer.signal_controller.snapshot()
        summary["signal_cycles"] = green_history
        summary["final_signal_states"] = final_snap.lane_states
        summary["final_signal_phase"] = final_snap.phase
        summary["final_active_lane"] = final_snap.active_lane
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Stage 3 traffic density analysis."""
    parser = argparse.ArgumentParser(
        description="Stage 3: Lane mapping & Indian PCU density estimation on .mp4 video."
    )
    parser.add_argument("--video", type=str, required=True, help="Path to input .mp4 video.")
    parser.add_argument(
        "--config", type=str, default="config/settings.yaml", help="Path to settings YAML."
    )
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--frame-skip", type=int, default=None, help="Process every Nth frame.")
    parser.add_argument("--save", type=str, default=None, help="Save annotated .mp4 output path.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV GUI window.")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to read.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for standalone Stage 3 testing."""
    args = parse_args()
    cfg = load_config(args.config)
    video_cfg = cfg.get("video", {})

    analyzer = TrafficAnalyzer.from_config(args.config)
    if args.conf is not None:
        analyzer.detector.confidence_threshold = args.conf

    frame_skip = args.frame_skip if args.frame_skip is not None else video_cfg.get("frame_skip", 2)
    resize_width = video_cfg.get("resize_width", 960)

    summary = analyze_video(
        video_path=args.video,
        analyzer=analyzer,
        resize_width=resize_width,
        frame_skip=frame_skip,
        display=not args.no_display,
        output_path=args.save,
        max_frames=args.max_frames,
    )

    print("Stage 3 Lane Density Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
