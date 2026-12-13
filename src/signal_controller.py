"""Adaptive traffic signal controller driven by Stage 3 lane PCU densities."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.density_estimator import LaneDensity
from src.utils import load_config

# BGR colors for traffic signal states
SIGNAL_COLORS: dict[str, tuple[int, int, int]] = {
    "GREEN": (60, 220, 60),
    "YELLOW": (0, 215, 255),
    "RED": (55, 65, 255),
}


@dataclass(frozen=True)
class SignalSnapshot:
    """Immutable view of the traffic signal state across all lanes."""

    active_lane: str
    phase: str  # "GREEN", "YELLOW", or "ALL_RED"
    remaining_seconds: float
    assigned_green_seconds: float
    lane_states: dict[str, str]
    skipped_cycles: dict[str, int]
    mode: str
    cycle_count: int
    selection_reason: str


class SignalController:
    """Selects priority lanes and computes dynamic Red/Yellow/Green timings."""

    def __init__(
        self,
        lane_names: Sequence[str],
        min_green_seconds: float = 10.0,
        max_green_seconds: float = 60.0,
        base_green_seconds: float = 10.0,
        seconds_per_pcu: float = 1.8,
        yellow_seconds: float = 3.0,
        all_red_seconds: float = 1.0,
        fixed_timer_seconds: float = 30.0,
        max_skipped_cycles: int | None = None,
        mode: str = "adaptive",
    ) -> None:
        if not lane_names:
            raise ValueError("At least one lane name must be provided to SignalController.")
        if min_green_seconds <= 0 or max_green_seconds < min_green_seconds:
            raise ValueError("Green signal bounds must satisfy 0 < min_green <= max_green.")
        if mode not in ("adaptive", "fixed"):
            raise ValueError("SignalController mode must be 'adaptive' or 'fixed'.")

        self.lane_names = list(lane_names)
        self.min_green_seconds = float(min_green_seconds)
        self.max_green_seconds = float(max_green_seconds)
        self.base_green_seconds = float(base_green_seconds)
        self.seconds_per_pcu = float(seconds_per_pcu)
        self.yellow_seconds = max(0.0, float(yellow_seconds))
        self.all_red_seconds = max(0.0, float(all_red_seconds))
        self.fixed_timer_seconds = float(fixed_timer_seconds)
        self.max_skipped_cycles = (
            int(max_skipped_cycles)
            if max_skipped_cycles is not None
            else max(1, len(self.lane_names) - 1)
        )
        self.mode = mode

        self.active_lane: str = self.lane_names[0]
        self.phase: str = "GREEN"
        self.assigned_green_seconds: float = (
            self.fixed_timer_seconds if self.mode == "fixed" else self.min_green_seconds
        )
        self.remaining_seconds: float = self.assigned_green_seconds
        self.skipped_cycles: dict[str, int] = {name: 0 for name in self.lane_names}
        self.cycle_count: int = 1
        self.selection_reason: str = (
            "Fixed Timer (Initial)" if self.mode == "fixed" else "Initial Cycle"
        )
        self._initialized_with_density: bool = False
        self._consecutive_same_lane: int = 1

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "config/settings.yaml",
        mode: str = "adaptive",
    ) -> SignalController:
        """Build a SignalController using lanes and signal settings from YAML."""
        cfg = load_config(config_path)
        lane_names = list(cfg.get("lanes", {}).keys())
        sig = cfg.get("signal", {})
        return cls(
            lane_names=lane_names,
            min_green_seconds=sig.get("min_green_seconds", 10),
            max_green_seconds=sig.get("max_green_seconds", 60),
            base_green_seconds=sig.get("base_green_seconds", 10),
            seconds_per_pcu=sig.get("seconds_per_pcu", 1.8),
            yellow_seconds=sig.get("yellow_seconds", 3),
            all_red_seconds=sig.get("all_red_seconds", 1),
            fixed_timer_seconds=sig.get("fixed_timer_seconds", 30),
            max_skipped_cycles=sig.get("max_skipped_cycles"),
            mode=mode,
        )

    def compute_green_duration(self, pcu_score: float) -> float:
        """Calculate clamped green light duration in seconds from PCU load."""
        if self.mode == "fixed":
            return round(self.fixed_timer_seconds, 1)

        raw = self.base_green_seconds + max(0.0, float(pcu_score)) * self.seconds_per_pcu
        clamped = max(self.min_green_seconds, min(self.max_green_seconds, raw))
        return round(clamped, 1)

    def _select_next_lane(
        self, lane_densities: dict[str, LaneDensity]
    ) -> tuple[str, str]:
        """Pick the next lane to receive GREEN while preventing starvation."""
        if len(self.lane_names) == 1:
            only = self.lane_names[0]
            return only, "Single Lane"

        current_idx = self.lane_names.index(self.active_lane)
        round_robin_next = self.lane_names[(current_idx + 1) % len(self.lane_names)]

        if self.mode == "fixed":
            return round_robin_next, "Fixed Round-Robin"

        pcu_map = {
            name: (lane_densities[name].pcu_score if name in lane_densities else 0.0)
            for name in self.lane_names
        }
        other_lanes = [name for name in self.lane_names if name != self.active_lane]
        other_waiting = [name for name in other_lanes if pcu_map[name] > 0.0]

        # 1. Anti-starvation: prioritize any waiting lane whose skipped turns hit the limit
        starving_waiting = [
            name
            for name in other_waiting
            if self.skipped_cycles[name] >= self.max_skipped_cycles
        ]
        if starving_waiting:
            chosen = max(
                starving_waiting,
                key=lambda name: (
                    self.skipped_cycles[name],
                    pcu_map[name],
                    -self.lane_names.index(name),
                ),
            )
            waited = self.skipped_cycles[chosen]
            return chosen, f"Starvation Prevention (waited {waited} turns)"

        # 2. Highest traffic demand among waiting lanes (excluding active lane for fair rotation)
        if other_waiting:
            chosen = max(
                other_waiting,
                key=lambda name: (
                    pcu_map[name],
                    self.skipped_cycles[name],
                    -self.lane_names.index(name),
                ),
            )
            return chosen, f"Highest Demand (PCU {pcu_map[chosen]:.1f})"

        # 3. Only current active lane has waiting traffic (allow one repeat, then rotate fairly)
        if pcu_map[self.active_lane] > 0.0 and self._consecutive_same_lane < 2:
            return (
                self.active_lane,
                f"Active Demand Only (PCU {pcu_map[self.active_lane]:.1f})",
            )

        # 4. No waiting traffic (or repeat cap reached): fair round-robin rotation
        return round_robin_next, "Fair Round-Robin"

    def _start_green_phase(
        self,
        lane_name: str,
        lane_densities: dict[str, LaneDensity],
        reason: str,
        increment_cycle: bool = True,
    ) -> None:
        """Activate GREEN on the chosen lane and update starvation counters."""
        if lane_name == self.active_lane and increment_cycle:
            self._consecutive_same_lane += 1
        else:
            self._consecutive_same_lane = 1

        self.active_lane = lane_name
        self.phase = "GREEN"
        pcu = lane_densities[lane_name].pcu_score if lane_name in lane_densities else 0.0
        self.assigned_green_seconds = self.compute_green_duration(pcu)
        self.remaining_seconds = self.assigned_green_seconds
        self.selection_reason = reason
        if increment_cycle:
            self.cycle_count += 1

        self.skipped_cycles[lane_name] = 0
        for other in self.lane_names:
            if other == lane_name:
                continue
            other_pcu = lane_densities[other].pcu_score if other in lane_densities else 0.0
            if other_pcu > 0.0:
                self.skipped_cycles[other] += 1

    def initialize_from_densities(
        self, lane_densities: dict[str, LaneDensity]
    ) -> SignalSnapshot:
        """On the very first frame, start GREEN on the highest-demand lane immediately."""
        if not self._initialized_with_density:
            self._initialized_with_density = True
            if self.mode == "adaptive" and lane_densities:
                busiest = max(
                    self.lane_names,
                    key=lambda name: (
                        lane_densities[name].pcu_score if name in lane_densities else 0.0,
                        -self.lane_names.index(name),
                    ),
                )
                busiest_pcu = lane_densities[busiest].pcu_score if busiest in lane_densities else 0.0
                reason = (
                    f"Initial Highest Demand (PCU {busiest_pcu:.1f})"
                    if busiest_pcu > 0.0
                    else "Initial Round-Robin"
                )
                self._start_green_phase(
                    busiest, lane_densities, reason=reason, increment_cycle=False
                )
        return self.snapshot()

    def step(
        self,
        elapsed_seconds: float,
        lane_densities: dict[str, LaneDensity],
    ) -> SignalSnapshot:
        """Advance signal timers by elapsed_seconds and transition phases if needed."""
        if not self._initialized_with_density:
            self.initialize_from_densities(lane_densities)

        dt = max(0.0, float(elapsed_seconds))
        while dt > 0.0:
            if dt < self.remaining_seconds:
                self.remaining_seconds = round(self.remaining_seconds - dt, 2)
                dt = 0.0
                break

            dt -= self.remaining_seconds
            if self.phase == "GREEN":
                if self.yellow_seconds > 0.0:
                    self.phase = "YELLOW"
                    self.remaining_seconds = self.yellow_seconds
                elif self.all_red_seconds > 0.0:
                    self.phase = "ALL_RED"
                    self.remaining_seconds = self.all_red_seconds
                else:
                    next_lane, reason = self._select_next_lane(lane_densities)
                    self._start_green_phase(next_lane, lane_densities, reason=reason)
            elif self.phase == "YELLOW":
                if self.all_red_seconds > 0.0:
                    self.phase = "ALL_RED"
                    self.remaining_seconds = self.all_red_seconds
                else:
                    next_lane, reason = self._select_next_lane(lane_densities)
                    self._start_green_phase(next_lane, lane_densities, reason=reason)
            else:  # ALL_RED
                next_lane, reason = self._select_next_lane(lane_densities)
                self._start_green_phase(next_lane, lane_densities, reason=reason)

        return self.snapshot()

    def snapshot(self) -> SignalSnapshot:
        """Return the current signal state across every configured lane."""
        lane_states: dict[str, str] = {}
        for name in self.lane_names:
            if self.phase == "ALL_RED":
                lane_states[name] = "RED"
            elif name == self.active_lane:
                lane_states[name] = self.phase
            else:
                lane_states[name] = "RED"

        return SignalSnapshot(
            active_lane=self.active_lane,
            phase=self.phase,
            remaining_seconds=round(self.remaining_seconds, 1),
            assigned_green_seconds=self.assigned_green_seconds,
            lane_states=lane_states,
            skipped_cycles=dict(self.skipped_cycles),
            mode=self.mode,
            cycle_count=self.cycle_count,
            selection_reason=self.selection_reason,
        )


def draw_signal_panel(
    frame: np.ndarray,
    snapshot: SignalSnapshot,
    origin: tuple[int, int] | None = None,
    alpha: float = 0.72,
) -> np.ndarray:
    """Render a traffic signal status panel for all lanes onto a frame copy."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    panel_w = 340
    row_h = 26
    header_h = 46
    panel_h = header_h + len(snapshot.lane_states) * row_h + 12

    if origin is None:
        x0 = max(10, width - panel_w - 14)
        y0 = max(10, height - panel_h - 14)
    else:
        x0, y0 = origin

    x1 = min(width - 4, x0 + panel_w)
    y1 = min(height - 4, y0 + panel_h)
    if x1 <= x0 or y1 <= y0:
        return annotated

    overlay = annotated.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0, annotated)
    cv2.rectangle(annotated, (x0, y0), (x1, y1), (100, 100, 100), 1)

    title = f"SIGNAL ({snapshot.mode.upper()}) | Cycle {snapshot.cycle_count}"
    cv2.putText(
        annotated, title, (x0 + 10, y0 + 20), font, 0.50, (0, 255, 160), 1, cv2.LINE_AA
    )
    cv2.putText(
        annotated,
        snapshot.selection_reason[:42],
        (x0 + 10, y0 + 38),
        font,
        0.42,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    for idx, (lane_name, state) in enumerate(snapshot.lane_states.items()):
        cy = y0 + header_h + idx * row_h + 14
        color = SIGNAL_COLORS.get(state, (180, 180, 180))
        cv2.circle(annotated, (x0 + 18, cy - 4), 7, color, -1)

        if state in ("GREEN", "YELLOW") or snapshot.phase == "ALL_RED":
            timer_text = (
                f"{state} {snapshot.remaining_seconds:.1f}s"
                if (lane_name == snapshot.active_lane or snapshot.phase == "ALL_RED")
                else state
            )
        else:
            waited = snapshot.skipped_cycles.get(lane_name, 0)
            timer_text = f"RED (wait:{waited})"

        row_text = f"{lane_name}: {timer_text}"
        cv2.putText(
            annotated, row_text, (x0 + 34, cy), font, 0.45, color, 1, cv2.LINE_AA
        )

    return annotated


def parse_args() -> argparse.Namespace:
    """Parse CLI options for running Stages 1-4 together on an .mp4 video."""
    parser = argparse.ArgumentParser(
        description="Stage 4: Adaptive Traffic Signal Control integrated with Stages 1-3."
    )
    parser.add_argument("--video", type=str, required=True, help="Path to input .mp4 video.")
    parser.add_argument(
        "--config", type=str, default="config/settings.yaml", help="Path to settings YAML."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("adaptive", "fixed"),
        default="adaptive",
        help="Signal controller mode ('adaptive' or 'fixed').",
    )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="Simulation speed multiplier for signal timer (e.g., 5.0 to preview cycles faster).",
    )
    parser.add_argument("--frame-skip", type=int, default=None, help="Process every Nth frame.")
    parser.add_argument("--save", type=str, default=None, help="Save annotated .mp4 output path.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV GUI window.")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to read.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint running Stages 1-4 end-to-end on a traffic video."""
    from src.traffic_analyzer import TrafficAnalyzer, analyze_video

    args = parse_args()
    cfg = load_config(args.config)
    video_cfg = cfg.get("video", {})

    controller = SignalController.from_config(args.config, mode=args.mode)
    analyzer = TrafficAnalyzer.from_config(args.config, signal_controller=controller)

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
        signal_time_scale=args.time_scale,
    )

    print("Stage 4 Intelligent Traffic Signal Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
