"""Shared helper utilities for configuration loading, resizing, and drawing."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

# BGR colors for OpenCV drawing per vehicle class
VEHICLE_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (60, 220, 60),          # Bright green
    "motorcycle": (0, 215, 255),   # Amber / yellow
    "bus": (255, 160, 40),         # Sky blue
    "truck": (60, 90, 255),        # Red-orange
}
DEFAULT_BOX_COLOR: tuple[int, int, int] = (200, 200, 200)

# BGR colors for congestion severity levels
DENSITY_COLORS: dict[str, tuple[int, int, int]] = {
    "Low": (60, 210, 60),        # Green
    "Moderate": (0, 215, 255),   # Yellow / Amber
    "High": (0, 140, 255),       # Orange
    "Severe": (50, 60, 255),     # Red
}


def load_config(config_path: str | Path = "config/settings.yaml") -> dict[str, Any]:
    """Load YAML configuration settings from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {path}")
    return data


def resize_frame(frame: np.ndarray, target_width: int | None) -> np.ndarray:
    """Resize a video frame to target_width while preserving aspect ratio."""
    if target_width is None or target_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width == 0 or width == target_width:
        return frame
    scale = target_width / float(width)
    target_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def get_vehicle_color(label: str) -> tuple[int, int, int]:
    """Return a consistent BGR color for a vehicle class label."""
    return VEHICLE_COLORS.get(label, DEFAULT_BOX_COLOR)


def get_density_color(level: str) -> tuple[int, int, int]:
    """Return a consistent BGR color for a traffic density level."""
    return DENSITY_COLORS.get(level, DEFAULT_BOX_COLOR)


def draw_hud_panel(
    frame: np.ndarray,
    lines: list[str],
    origin: tuple[int, int] = (14, 14),
    alpha: float = 0.65,
) -> np.ndarray:
    """Draw a semi-transparent heads-up display panel with status lines."""
    if not lines:
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.58
    thickness = 1
    line_height = 24
    padding_x = 12
    padding_y = 10

    max_text_width = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines)
    box_w = max_text_width + padding_x * 2
    box_h = len(lines) * line_height + padding_y * 2

    x0, y0 = origin
    x1 = min(frame.shape[1], x0 + box_w)
    y1 = min(frame.shape[0], y0 + box_h)
    if x1 <= x0 or y1 <= y0:
        return frame

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (90, 90, 90), 1)

    for idx, line in enumerate(lines):
        text_y = y0 + padding_y + (idx + 1) * line_height - 6
        color = (0, 255, 160) if idx == 0 else (240, 240, 240)
        cv2.putText(
            frame,
            line,
            (x0 + padding_x, text_y),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
    return frame
