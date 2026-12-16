"""YOLOv8 vehicle detection module for traffic video processing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.downloads import attempt_download_asset

from src.utils import draw_hud_panel, get_vehicle_color, load_config, resize_frame

# Default COCO class IDs for motorized road vehicles
DEFAULT_TARGET_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class Detection:
    """Represents a single detected vehicle in a video frame."""

    class_id: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    bottom_center: tuple[int, int]


@dataclass
class DetectionResult:
    """Aggregated vehicle detections and counts for a single frame."""

    detections: list[Detection]
    counts_by_class: dict[str, int]
    total_count: int


class VehicleDetector:
    """Runs YOLOv8 inference on frames and filters for road vehicles."""

    def __init__(
        self,
        model_path: str | Path = "models/yolov8n.pt",
        confidence_threshold: float = 0.35,
        device: str = "cpu",
        target_classes: dict[int, str] | None = None,
        imgsz: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.confidence_threshold = float(confidence_threshold)
        self.device = device
        self.imgsz = int(imgsz)
        self.target_classes = (
            {int(k): str(v) for k, v in target_classes.items()}
            if target_classes is not None
            else dict(DEFAULT_TARGET_CLASSES)
        )

        if not self.model_path.is_file():
            if self.model_path.name != "yolov8n.pt":
                raise FileNotFoundError(
                    f"YOLO model weights not found: {self.model_path}. "
                    "Provide the configured weights file or set detector.model_path "
                    "to yolov8n.pt."
                )
            try:
                downloaded_path = Path(attempt_download_asset(str(self.model_path)))
            except (ConnectionError, OSError, RuntimeError) as exc:
                raise RuntimeError(
                    f"Unable to download YOLOv8n weights to '{self.model_path}'. "
                    "Check your network connection, or place a valid yolov8n.pt file "
                    "at that path."
                ) from exc

            if not downloaded_path.is_file() or downloaded_path.stat().st_size == 0:
                raise RuntimeError(
                    f"YOLOv8n weight acquisition did not produce a valid file at "
                    f"'{downloaded_path}'. Check the download and try again."
                )
            self.model_path = downloaded_path

        try:
            self.model = YOLO(str(self.model_path))
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"Unable to load YOLO model weights from '{self.model_path}'. "
                "Verify that the file is a valid Ultralytics model."
            ) from exc

    @classmethod
    def from_config(cls, config_path: str | Path = "config/settings.yaml") -> VehicleDetector:
        """Create a VehicleDetector using settings from YAML config."""
        cfg = load_config(config_path)
        det_cfg = cfg.get("detector", {})
        return cls(
            model_path=det_cfg.get("model_path", "models/yolov8n.pt"),
            confidence_threshold=det_cfg.get("confidence_threshold", 0.35),
            device=det_cfg.get("device", "cpu"),
            target_classes=det_cfg.get("target_classes", DEFAULT_TARGET_CLASSES),
            imgsz=det_cfg.get("imgsz", 640),
        )

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Detect vehicles in a BGR image frame and return structured counts."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            device=self.device,
            imgsz=self.imgsz,
            classes=list(self.target_classes.keys()),
            verbose=False,
        )

        detections: list[Detection] = []
        counts_by_class: dict[str, int] = {name: 0 for name in self.target_classes.values()}

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().numpy()
            cls_list = boxes.cls.cpu().numpy().astype(int)
            conf_list = boxes.conf.cpu().numpy()

            for (x1, y1, x2, y2), cls_id, conf in zip(xyxy_list, cls_list, conf_list):
                label = self.target_classes.get(int(cls_id))
                if label is None:
                    continue

                ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
                bottom_center = ((ix1 + ix2) // 2, iy2)

                detections.append(
                    Detection(
                        class_id=int(cls_id),
                        label=label,
                        confidence=float(conf),
                        bbox=(ix1, iy1, ix2, iy2),
                        bottom_center=bottom_center,
                    )
                )
                counts_by_class[label] = counts_by_class.get(label, 0) + 1

        return DetectionResult(
            detections=detections,
            counts_by_class=counts_by_class,
            total_count=len(detections),
        )

    def annotate_frame(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        show_hud: bool = True,
        extra_hud_lines: Iterable[str] | None = None,
    ) -> np.ndarray:
        """Draw bounding boxes, vehicle labels, and count HUD onto a frame copy."""
        annotated = frame.copy()

        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            color = get_vehicle_color(det.label)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label_text = f"{det.label} {det.confidence:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
            )
            label_top = max(0, y1 - text_h - baseline - 6)
            cv2.rectangle(
                annotated,
                (x1, label_top),
                (x1 + text_w + 8, label_top + text_h + baseline + 6),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label_text,
                (x1 + 4, label_top + text_h + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )
            cv2.circle(annotated, det.bottom_center, 3, color, -1)

        if show_hud:
            breakdown = " | ".join(
                f"{name.title()}: {count}" for name, count in result.counts_by_class.items()
            )
            hud_lines = [f"Detected Vehicles: {result.total_count}", breakdown]
            if extra_hud_lines:
                hud_lines.extend(extra_hud_lines)
            draw_hud_panel(annotated, hud_lines)

        return annotated


def process_video(
    video_path: str | Path,
    detector: VehicleDetector,
    resize_width: int | None = 960,
    frame_skip: int = 1,
    display: bool = True,
    output_path: str | Path | None = None,
    max_frames: int | None = None,
) -> dict[str, float | int | dict[str, int]]:
    """Read an .mp4 video with OpenCV, detect/count vehicles, and display or save output."""
    source = Path(video_path)
    if not source.exists():
        raise FileNotFoundError(f"Video file not found: {source}")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file with OpenCV: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    effective_skip = max(1, int(frame_skip))
    writer: cv2.VideoWriter | None = None

    frames_read = 0
    frames_processed = 0
    total_vehicle_observations = 0
    max_vehicles_in_frame = 0
    cumulative_by_class: dict[str, int] = {name: 0 for name in detector.target_classes.values()}

    try:
        while True:
            if max_frames is not None and frames_read >= max_frames:
                break

            ok, frame = cap.read()
            if not ok:
                break

            frames_read += 1

            if (frames_read - 1) % effective_skip != 0:
                continue

            resized = resize_frame(frame, resize_width)
            result = detector.detect(resized)
            annotated = detector.annotate_frame(
                resized,
                result,
                show_hud=True,
                extra_hud_lines=[f"Frame: {frames_read}"],
            )

            frames_processed += 1
            total_vehicle_observations += result.total_count
            max_vehicles_in_frame = max(max_vehicles_in_frame, result.total_count)
            for label, count in result.counts_by_class.items():
                cumulative_by_class[label] = cumulative_by_class.get(label, 0) + count

            if output_path is not None:
                if writer is None:
                    out_file = Path(output_path)
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    out_fps = max(1.0, fps / effective_skip)
                    writer = cv2.VideoWriter(str(out_file), fourcc, out_fps, (w, h))
                writer.write(annotated)

            if display:
                cv2.imshow("AI Traffic Signal - Vehicle Detection (Press Q to Quit)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    avg_vehicles = (
        round(total_vehicle_observations / frames_processed, 2) if frames_processed > 0 else 0.0
    )
    return {
        "frames_read": frames_read,
        "frames_processed": frames_processed,
        "avg_vehicles_per_frame": avg_vehicles,
        "max_vehicles_in_frame": max_vehicles_in_frame,
        "cumulative_by_class": cumulative_by_class,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line options for running Stage 2 vehicle detection."""
    parser = argparse.ArgumentParser(
        description="Stage 2: Detect and count vehicles in a traffic .mp4 video using YOLOv8n."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input .mp4 traffic video.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Override YOLO confidence threshold (e.g., 0.35).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help="Process every Nth frame (default from config).",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save annotated output .mp4 video.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening an OpenCV GUI window.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after reading at most N frames (useful for quick tests).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for standalone Stage 2 testing."""
    args = parse_args()
    cfg = load_config(args.config)
    video_cfg = cfg.get("video", {})

    detector = VehicleDetector.from_config(args.config)
    if args.conf is not None:
        detector.confidence_threshold = args.conf

    frame_skip = args.frame_skip if args.frame_skip is not None else video_cfg.get("frame_skip", 2)
    resize_width = video_cfg.get("resize_width", 960)

    summary = process_video(
        video_path=args.video,
        detector=detector,
        resize_width=resize_width,
        frame_skip=frame_skip,
        display=not args.no_display,
        output_path=args.save,
        max_frames=args.max_frames,
    )

    print("Detection Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
