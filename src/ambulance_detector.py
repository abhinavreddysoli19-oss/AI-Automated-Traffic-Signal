"""Custom-class ambulance detection and consecutive-frame confirmation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Mapping

import cv2
import numpy as np
from ultralytics import YOLO

from src.lane_counter import LaneCounter


@dataclass(frozen=True)
class AmbulanceDetection:
    """One ambulance-class detection with a stable in-process track identity."""

    bbox: tuple[int, int, int, int]
    bottom_center: tuple[int, int]
    confidence: float
    track_id: int
    lane_name: str | None
    lane_status: str


@dataclass(frozen=True)
class AmbulanceFrameStatus:
    """Current model and confirmation state for dashboard and emergency logic."""

    model_available: bool
    state: str
    detections: tuple[AmbulanceDetection, ...] = ()
    confidence: float | None = None
    lane_name: str | None = None
    track_id: int | None = None
    consecutive_frames: int = 0
    required_frames: int = 0
    request_active: bool = False
    message: str | None = None


@dataclass
class _Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    consecutive_frames: int
    missed_frames: int = 0
    confirmed: bool = False
    lane_name: str | None = None
    lane_status: str = "uncertain"


class AmbulanceDetector:
    """Runs only a configured custom YOLO model with a dedicated ambulance class.

    Missing or incompatible weights are represented as an unavailable model. This
    detector never downloads weights or falls back to the general COCO model.
    """

    def __init__(
        self,
        model_path: str | Path = "models/ambulance_yolov8.pt",
        confidence_threshold: float = 0.55,
        confirmation_frames: int = 3,
        stale_frames: int = 5,
        device: str = "cpu",
        iou_threshold: float = 0.30,
        *,
        model: YOLO | None = None,
        model_load_error: str | None = None,
    ) -> None:
        confidence = float(confidence_threshold)
        iou = float(iou_threshold)
        if not 0.0 < confidence <= 1.0:
            raise ValueError("Ambulance confidence threshold must be in (0, 1].")
        if type(confirmation_frames) is not int or confirmation_frames < 1:
            raise ValueError("Ambulance confirmation_frames must be a positive integer.")
        if type(stale_frames) is not int or stale_frames < 1:
            raise ValueError("Ambulance stale_frames must be a positive integer.")
        if not 0.0 <= iou <= 1.0:
            raise ValueError("Ambulance IoU threshold must be between 0 and 1.")

        self.model_path = Path(model_path)
        self.confidence_threshold = confidence
        self.confirmation_frames = confirmation_frames
        self.stale_frames = stale_frames
        self.device = str(device)
        self.iou_threshold = iou
        self.model: YOLO | None = None
        self.class_id: int | None = None
        self.model_error: str | None = None
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1
        self._selected_track_id: int | None = None

        if model_load_error is not None:
            self.model_error = model_load_error
            return
        if model is None and not self.model_path.is_file():
            self.model_error = f"Custom ambulance weights not found: {self.model_path}"
            return

        if model is None:
            try:
                model = YOLO(str(self.model_path))
            except (
                EOFError,
                FileNotFoundError,
                KeyError,
                ModuleNotFoundError,
                OSError,
                pickle.UnpicklingError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                self.model_error = f"Unable to load custom ambulance weights: {exc}"
                return

        self.class_id = self._find_ambulance_class(getattr(model, "names", None))
        if self.class_id is None:
            self.model_error = (
                "Configured weights do not contain a dedicated 'ambulance' class."
            )
            return
        self.model = model

    def new_session(self) -> AmbulanceDetector:
        """Create fresh tracking state while reusing the loaded model resource."""
        return AmbulanceDetector(
            model_path=self.model_path,
            confidence_threshold=self.confidence_threshold,
            confirmation_frames=self.confirmation_frames,
            stale_frames=self.stale_frames,
            device=self.device,
            iou_threshold=self.iou_threshold,
            model=self.model,
            model_load_error=self.model_error,
        )

    @staticmethod
    def _find_ambulance_class(names: object) -> int | None:
        if isinstance(names, Mapping):
            entries = names.items()
        elif isinstance(names, (list, tuple)):
            entries = enumerate(names)
        else:
            return None
        for class_id, name in entries:
            if str(name).strip().casefold() == "ambulance":
                try:
                    return int(class_id)
                except (TypeError, ValueError):
                    return None
        return None

    @staticmethod
    def _iou(
        first: tuple[int, int, int, int],
        second: tuple[int, int, int, int],
    ) -> float:
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
        second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union else 0.0

    def _resolve_lane(
        self,
        bottom_center: tuple[int, int],
        lane_counter: LaneCounter,
        frame_shape: tuple[int, ...],
    ) -> tuple[str | None, str]:
        polygons = lane_counter.get_pixel_polygons(frame_shape)
        matches = [
            lane_name
            for lane_name, polygon in polygons.items()
            if cv2.pointPolygonTest(polygon, bottom_center, False) >= 0
        ]
        if len(matches) == 1:
            return matches[0], "identified"
        if len(matches) > 1:
            return None, "ambiguous"
        return None, "outside_lane"

    def _parse_predictions(
        self,
        frame: np.ndarray,
        lane_counter: LaneCounter,
    ) -> list[tuple[tuple[int, int, int, int], float, str | None, str]]:
        assert self.model is not None and self.class_id is not None
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            device=self.device,
            classes=[self.class_id],
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        detections: list[
            tuple[tuple[int, int, int, int], float, str | None, str]
        ] = []
        for coordinates, class_id, score in zip(xyxy, class_ids, confidences):
            confidence = float(score)
            if class_id != self.class_id or confidence < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = (int(round(value)) for value in coordinates)
            bbox = (x1, y1, x2, y2)
            bottom_center = ((x1 + x2) // 2, y2)
            lane_name, lane_status = self._resolve_lane(
                bottom_center,
                lane_counter,
                frame.shape,
            )
            detections.append((bbox, confidence, lane_name, lane_status))
        return detections

    def _assign_tracks(
        self,
        detections: list[tuple[tuple[int, int, int, int], float, str | None, str]],
    ) -> tuple[AmbulanceDetection, ...]:
        unmatched_track_ids = set(self._tracks)
        tracked: list[AmbulanceDetection] = []

        for bbox, confidence, lane_name, lane_status in detections:
            candidates = [
                (self._iou(bbox, self._tracks[track_id].bbox), track_id)
                for track_id in unmatched_track_ids
            ]
            best_iou, track_id = max(candidates, default=(0.0, -1))
            if best_iou >= self.iou_threshold:
                track = self._tracks[track_id]
                unmatched_track_ids.remove(track_id)
                if track.missed_frames == 0:
                    track.consecutive_frames += 1
                else:
                    track.consecutive_frames = 1
                    track.confirmed = False
                track.missed_frames = 0
                track.bbox = bbox
                track.confidence = confidence
                track.lane_name = lane_name
                track.lane_status = lane_status
            else:
                track_id = self._next_track_id
                self._next_track_id += 1
                track = _Track(
                    track_id=track_id,
                    bbox=bbox,
                    confidence=confidence,
                    consecutive_frames=1,
                    lane_name=lane_name,
                    lane_status=lane_status,
                )
                self._tracks[track_id] = track

            if track.consecutive_frames >= self.confirmation_frames:
                track.confirmed = True
            tracked.append(
                AmbulanceDetection(
                    bbox=bbox,
                    bottom_center=((bbox[0] + bbox[2]) // 2, bbox[3]),
                    confidence=confidence,
                    track_id=track_id,
                    lane_name=lane_name,
                    lane_status=lane_status,
                )
            )

        for track_id in unmatched_track_ids:
            track = self._tracks[track_id]
            track.missed_frames += 1
            track.consecutive_frames = 0
            if track.missed_frames >= self.stale_frames:
                del self._tracks[track_id]
        return tuple(tracked)

    def detect(
        self,
        frame: np.ndarray,
        lane_counter: LaneCounter,
    ) -> AmbulanceFrameStatus:
        """Detect, associate, and confirm ambulance detections in one frame."""
        if self.model is None:
            return AmbulanceFrameStatus(
                model_available=False,
                state="MODEL_UNAVAILABLE",
                required_frames=self.confirmation_frames,
                message=self.model_error,
            )
        if frame is None or frame.size == 0:
            raise ValueError("Ambulance detector input frame is empty or None.")

        detections = self._assign_tracks(
            self._parse_predictions(frame, lane_counter)
        )
        if detections:
            selected = max(
                detections,
                key=lambda item: (
                    self._tracks[item.track_id].confirmed,
                    item.confidence,
                ),
            )
            self._selected_track_id = selected.track_id
            track = self._tracks[selected.track_id]
            if not track.confirmed:
                state = "POSSIBLE"
            elif selected.lane_name is None:
                state = "LANE_UNCERTAIN"
            else:
                state = "CONFIRMED"
            return AmbulanceFrameStatus(
                model_available=True,
                state=state,
                detections=detections,
                confidence=selected.confidence,
                lane_name=selected.lane_name,
                track_id=selected.track_id,
                consecutive_frames=track.consecutive_frames,
                required_frames=self.confirmation_frames,
                request_active=track.confirmed and selected.lane_name is not None,
                message=(
                    "Lane identification is uncertain; emergency priority was not requested."
                    if state == "LANE_UNCERTAIN"
                    else None
                ),
            )

        selected_track = self._tracks.get(self._selected_track_id or -1)
        if selected_track is not None and selected_track.confirmed:
            return AmbulanceFrameStatus(
                model_available=True,
                state="STALE",
                confidence=selected_track.confidence,
                lane_name=selected_track.lane_name,
                track_id=selected_track.track_id,
                consecutive_frames=0,
                required_frames=self.confirmation_frames,
                request_active=(
                    selected_track.missed_frames < self.stale_frames
                    and selected_track.lane_name is not None
                ),
                message="Last confirmed detection is temporarily not visible.",
            )

        if self._selected_track_id not in self._tracks:
            self._selected_track_id = None
        return AmbulanceFrameStatus(
            model_available=True,
            state="MONITORING",
            required_frames=self.confirmation_frames,
        )

    def annotate_frame(
        self,
        frame: np.ndarray,
        status: AmbulanceFrameStatus,
    ) -> np.ndarray:
        """Draw actual ambulance detections without modifying the input frame."""
        annotated = frame.copy()
        for detection in status.detections:
            x1, y1, x2, y2 = detection.bbox
            color = (0, 165, 255) if detection.lane_name else (0, 190, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"Ambulance {detection.confidence:.2f}"
            if detection.lane_name:
                label += f" · {detection.lane_name}"
            cv2.putText(
                annotated,
                label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
                cv2.LINE_AA,
            )
        return annotated
