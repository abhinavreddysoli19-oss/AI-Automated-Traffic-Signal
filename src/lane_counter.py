"""Lane polygon mapping and per-lane vehicle counting module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.detector import Detection, DetectionResult
from src.utils import get_density_color, load_config

# Distinct BGR outline colors for up to 4+ lanes
DEFAULT_LANE_COLORS: list[tuple[int, int, int]] = [
    (255, 190, 60),   # Cyan-blue
    (80, 220, 100),   # Green
    (0, 185, 255),    # Amber-orange
    (220, 110, 255),  # Violet
]


@dataclass
class LaneStats:
    """Vehicle counts and assigned detections for a single road lane."""

    lane_name: str
    vehicle_count: int
    counts_by_class: dict[str, int]
    detections: list[Detection]


class LaneCounter:
    """Maps detected vehicles into named lane ROI polygons."""

    def __init__(
        self,
        lanes: dict[str, Sequence[Sequence[float]]],
        vehicle_classes: Sequence[str] | None = None,
    ) -> None:
        if not lanes:
            raise ValueError("At least one lane polygon must be defined.")
        for lane_name, points in lanes.items():
            if len(points) < 3:
                raise ValueError(f"Lane '{lane_name}' polygon must have at least 3 points.")

        self.lanes: dict[str, list[tuple[float, float]]] = {
            name: [(float(pt[0]), float(pt[1])) for pt in pts]
            for name, pts in lanes.items()
        }
        self.vehicle_classes = (
            list(vehicle_classes)
            if vehicle_classes is not None
            else ["car", "motorcycle", "bus", "truck"]
        )
        self._polygon_cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    @classmethod
    def from_config(cls, config_path: str | Path = "config/settings.yaml") -> LaneCounter:
        """Create a LaneCounter using lane polygons from YAML config."""
        cfg = load_config(config_path)
        lanes = cfg.get("lanes", {})
        target_classes = cfg.get("detector", {}).get("target_classes", {})
        vehicle_classes = list(target_classes.values()) if target_classes else None
        return cls(lanes=lanes, vehicle_classes=vehicle_classes)

    def get_pixel_polygons(self, frame_shape: tuple[int, ...]) -> dict[str, np.ndarray]:
        """Convert normalized (0..1) or pixel lane coordinates into int32 OpenCV polygons."""
        height, width = frame_shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid frame dimensions: {frame_shape}")

        key = (height, width)
        cached = self._polygon_cache.get(key)
        if cached is not None:
            return cached

        pixel_polys: dict[str, np.ndarray] = {}
        for lane_name, points in self.lanes.items():
            is_normalized = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in points)
            coords = [
                (
                    int(round(x * width)) if is_normalized else int(round(x)),
                    int(round(y * height)) if is_normalized else int(round(y)),
                )
                for x, y in points
            ]
            pixel_polys[lane_name] = np.array(coords, dtype=np.int32)

        self._polygon_cache[key] = pixel_polys
        return pixel_polys

    def assign_detections(
        self,
        detection_result: DetectionResult,
        frame_shape: tuple[int, ...],
    ) -> tuple[dict[str, LaneStats], list[Detection]]:
        """Assign each detected vehicle to its matching lane using bottom_center."""
        pixel_polys = self.get_pixel_polygons(frame_shape)

        lane_stats: dict[str, LaneStats] = {
            lane_name: LaneStats(
                lane_name=lane_name,
                vehicle_count=0,
                counts_by_class={cls_name: 0 for cls_name in self.vehicle_classes},
                detections=[],
            )
            for lane_name in self.lanes
        }
        unassigned: list[Detection] = []

        for det in detection_result.detections:
            matched_lane: str | None = None
            point = (float(det.bottom_center[0]), float(det.bottom_center[1]))
            for lane_name, polygon in pixel_polys.items():
                if cv2.pointPolygonTest(polygon, point, False) >= 0:
                    matched_lane = lane_name
                    break

            if matched_lane is None:
                unassigned.append(det)
                continue

            stats = lane_stats[matched_lane]
            stats.detections.append(det)
            stats.vehicle_count += 1
            stats.counts_by_class[det.label] = stats.counts_by_class.get(det.label, 0) + 1

        return lane_stats, unassigned

    def draw_lanes(
        self,
        frame: np.ndarray,
        lane_stats: dict[str, LaneStats] | None = None,
        density_levels: dict[str, str] | None = None,
        pcu_scores: dict[str, float] | None = None,
        alpha: float = 0.16,
    ) -> np.ndarray:
        """Overlay lane polygons, labels, counts, and optional density badges on a frame."""
        annotated = frame.copy()
        overlay = frame.copy()
        pixel_polys = self.get_pixel_polygons(frame.shape)

        for idx, (lane_name, polygon) in enumerate(pixel_polys.items()):
            level = density_levels.get(lane_name) if density_levels else None
            color = (
                get_density_color(level)
                if level is not None
                else DEFAULT_LANE_COLORS[idx % len(DEFAULT_LANE_COLORS)]
            )

            cv2.fillPoly(overlay, [polygon], color)
            cv2.polylines(annotated, [polygon], isClosed=True, color=color, thickness=2)

            anchor_x = int(np.min(polygon[:, 0])) + 8
            anchor_y = int(np.min(polygon[:, 1])) + 24

            stats = lane_stats.get(lane_name) if lane_stats else None
            if stats is not None and pcu_scores is not None and level is not None:
                badge = (
                    f"{lane_name}: {stats.vehicle_count} veh | "
                    f"PCU {pcu_scores[lane_name]:.1f} ({level})"
                )
            elif stats is not None:
                badge = f"{lane_name}: {stats.vehicle_count} veh"
            else:
                badge = lane_name

            (tw, th), baseline = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.rectangle(
                annotated,
                (anchor_x - 4, max(0, anchor_y - th - 6)),
                (anchor_x + tw + 6, anchor_y + baseline + 4),
                (20, 20, 20),
                -1,
            )
            cv2.putText(
                annotated,
                badge,
                (anchor_x, anchor_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0, annotated)
        return annotated
