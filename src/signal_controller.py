"""Adaptive traffic signal controller driven by Stage 3 lane PCU densities."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.density_estimator import LaneDensity
from src.emergency_detection import EmergencyEvent, EmergencySignal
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
    emergency_lane: str | None = None
    emergency_status: str = "INACTIVE"
    emergency_source: str = "none"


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
        emergency_timeout_seconds: float = 120.0,
        emergency_recovery_seconds: float = 5.0,
        emergency_input_max_age_seconds: float = 5.0,
        junction_id: str = "JUNCTION-1",
    ) -> None:
        if not lane_names:
            raise ValueError("At least one lane name must be provided to SignalController.")
        if min_green_seconds <= 0 or max_green_seconds < min_green_seconds:
            raise ValueError("Green signal bounds must satisfy 0 < min_green <= max_green.")
        if mode not in ("adaptive", "fixed"):
            raise ValueError("SignalController mode must be 'adaptive' or 'fixed'.")
        emergency_timeout = float(emergency_timeout_seconds)
        emergency_recovery = float(emergency_recovery_seconds)
        input_max_age = float(emergency_input_max_age_seconds)
        if not all(
            math.isfinite(value)
            for value in (emergency_timeout, emergency_recovery, input_max_age)
        ):
            raise ValueError("Emergency timing settings must be finite.")
        if emergency_timeout <= 0:
            raise ValueError("Emergency timeout must be greater than zero.")
        if emergency_recovery < 0:
            raise ValueError("Emergency recovery time cannot be negative.")
        if input_max_age <= 0:
            raise ValueError("Emergency input max age must be greater than zero.")
        if not isinstance(junction_id, str) or not junction_id.strip():
            raise ValueError("Junction ID must be a non-empty string.")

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
        self.emergency_timeout_seconds = emergency_timeout
        self.emergency_recovery_seconds = emergency_recovery
        self.emergency_input_max_age_seconds = input_max_age
        self.junction_id = junction_id.strip()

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
        self._emergency_lane: str | None = None
        self._emergency_source = "none"
        self._emergency_elapsed = 0.0
        self._recovery_lane: str | None = None
        self._recovering_emergency = False
        self._emergency_clearance = False
        self._emergency_clearance_lane: str | None = None
        self._emergency_events: list[EmergencyEvent] = []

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
            emergency_timeout_seconds=cfg.get("emergency", {}).get(
                "timeout_seconds", 120
            ),
            emergency_recovery_seconds=cfg.get("emergency", {}).get(
                "recovery_green_seconds", 5
            ),
            emergency_input_max_age_seconds=cfg.get("emergency", {}).get(
                "input_max_age_seconds", 5
            ),
            junction_id=cfg.get("emergency", {}).get("junction_id", "JUNCTION-1"),
        )

    def _record_emergency_event(
        self,
        status: str,
        action: str,
        lane_name: str | None = None,
        source: str | None = None,
    ) -> None:
        self._emergency_events.append(
            EmergencyEvent(
                timestamp=datetime.now(timezone.utc),
                junction_id=self.junction_id,
                status=status,
                priority_lane=lane_name,
                signal_action=action,
                source=source or self._emergency_source,
            )
        )

    def drain_emergency_events(self) -> list[EmergencyEvent]:
        """Return and clear events emitted since the previous drain."""
        events = self._emergency_events
        self._emergency_events = []
        return events

    def record_rejected_emergency(
        self,
        status: str,
        action: str,
        lane_name: str | None = None,
        source: str = "unknown",
    ) -> None:
        """Log an emergency input that was not submitted for signal priority."""
        self._record_emergency_event(status, action, lane_name, source)

    def _start_yellow(
        self,
        reason: str,
        emergency_clearance: bool = False,
        lane_name: str | None = None,
    ) -> None:
        self.phase = "YELLOW"
        self.remaining_seconds = self.yellow_seconds
        self.selection_reason = reason
        self._emergency_clearance = emergency_clearance
        self._emergency_clearance_lane = (
            lane_name or self._emergency_lane or self._recovery_lane
            if emergency_clearance
            else None
        )
        if emergency_clearance:
            self._record_emergency_event(
                "ACTIVE", "yellow_clearance_started", self._emergency_clearance_lane
            )

    def _release_emergency(self, status: str, action: str) -> None:
        """Release priority without changing a conflicting signal unsafely."""
        lane_name = self._emergency_lane
        if lane_name is None:
            return
        source = self._emergency_source
        self._emergency_lane = None
        self._emergency_elapsed = 0.0
        self._record_emergency_event(status, action, lane_name, source)

        if self.phase == "GREEN" and self.active_lane == lane_name:
            self._recovery_lane = lane_name
            self._recovering_emergency = self.emergency_recovery_seconds > 0.0
            if self._recovering_emergency:
                self.remaining_seconds = self.emergency_recovery_seconds
                self.selection_reason = "Emergency Recovery Green"
                self._record_emergency_event(
                    "RECOVERING", "recovery_green_started", lane_name, source
                )
            else:
                self._recovery_lane = None
                self._start_yellow(
                    "Emergency Recovery Clearance",
                    emergency_clearance=True,
                    lane_name=lane_name,
                )
                self._record_emergency_event(
                    "RECOVERING", "recovery_clearance_started", lane_name, source
                )

    def _accept_emergency(self, signal: EmergencySignal) -> None:
        lane_name = signal.lane_name
        if signal.junction_id is not None and signal.junction_id != self.junction_id:
            self._record_emergency_event(
                "INVALID",
                "request_for_different_junction",
                lane_name,
                signal.source,
            )
            return
        if lane_name not in self.lane_names:
            self._record_emergency_event(
                "INVALID", "unknown_priority_lane", lane_name, signal.source
            )
            self._release_emergency("LOST", "invalid_input_released_priority")
            return
        age_seconds = (datetime.now(timezone.utc) - signal.timestamp).total_seconds()
        if age_seconds > self.emergency_input_max_age_seconds or age_seconds < -2.0:
            self._record_emergency_event(
                "EXPIRED", "stale_or_future_input_rejected", lane_name, signal.source
            )
            self._release_emergency("LOST", "expired_input_released_priority")
            return
        if self.yellow_seconds <= 0.0 or self.all_red_seconds <= 0.0:
            self._record_emergency_event(
                "REJECTED",
                "positive_yellow_and_all_red_required",
                lane_name,
                signal.source,
            )
            self._release_emergency("LOST", "unsafe_clearance_configuration")
            return

        if self._emergency_lane == lane_name and self._emergency_source == signal.source:
            return
        if self._emergency_lane is not None:
            self._record_emergency_event(
                "INVALID",
                "conflicting_emergency_input_ignored",
                lane_name,
                signal.source,
            )
            return

        self._emergency_lane = lane_name
        self._emergency_source = signal.source
        self._emergency_elapsed = 0.0
        self._recovery_lane = None
        self._recovering_emergency = False
        self._record_emergency_event(
            "ACTIVE", "priority_requested", lane_name, signal.source
        )
        if self.phase == "GREEN" and self.active_lane != lane_name:
            self._start_yellow("Emergency Priority Clearance", emergency_clearance=True)
        elif self.phase == "GREEN":
            self.selection_reason = "Emergency Priority (Lane Already Green)"
            self._record_emergency_event(
                "ACTIVE", "priority_lane_already_green", lane_name, signal.source
            )
        else:
            self._record_emergency_event(
                "ACTIVE", "priority_queued_during_clearance", lane_name, signal.source
            )

    def _update_emergency_input(self, signal: EmergencySignal | None) -> None:
        if signal is None:
            if self._emergency_lane is not None:
                self._release_emergency("LOST", "input_lost_priority_released")
            return
        if not isinstance(signal, EmergencySignal):
            self._record_emergency_event(
                "INVALID", "unsupported_input_type", source="unknown"
            )
            self._release_emergency("LOST", "invalid_input_priority_released")
            return
        if not signal.active:
            if self._emergency_lane is not None:
                if signal.source == self._emergency_source:
                    self._release_emergency("CLEARED", "emergency_input_cleared")
                else:
                    self._record_emergency_event(
                        "INVALID",
                        "clear_from_unmatched_source_ignored",
                        signal.lane_name,
                        signal.source,
                    )
            return
        self._accept_emergency(signal)

    def compute_green_duration(self, pcu_score: float) -> float:
        """Calculate clamped green light duration in seconds from PCU load."""
        if self.mode == "fixed":
            return round(self.fixed_timer_seconds, 1)

        raw = self.base_green_seconds + max(0.0, float(pcu_score)) * self.seconds_per_pcu
        clamped = max(self.min_green_seconds, min(self.max_green_seconds, raw))
        return round(clamped, 1)

    def _select_next_lane(
        self,
        lane_densities: dict[str, LaneDensity],
        coordination_context: dict[str, object] | None = None,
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
        effective_pcu_map = dict(pcu_map)
        coordination_reasons: dict[str, str] = {}
        if coordination_context:
            for name in self.lane_names:
                coordination = coordination_context.get(name)
                if coordination is not None:
                    multiplier = getattr(coordination, "green_multiplier", 1.0)
                    if isinstance(multiplier, (int, float)) and multiplier > 0:
                        effective_pcu_map[name] = pcu_map[name] * float(multiplier)
                        coordination_reasons[name] = getattr(
                            coordination,
                            "reason",
                            "Coordination adjustment",
                        )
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
                    effective_pcu_map[name],
                    self.skipped_cycles[name],
                    -self.lane_names.index(name),
                ),
            )
            coordination_reason = coordination_reasons.get(chosen)
            if coordination_reason and effective_pcu_map[chosen] != pcu_map[chosen]:
                return (
                    chosen,
                    f"Highest Demand (PCU {pcu_map[chosen]:.1f}; "
                    f"{coordination_reason})",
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
        coordination_context: dict[str, object] | None = None,
    ) -> None:
        """Activate GREEN on the chosen lane and update starvation counters."""
        if lane_name == self.active_lane and increment_cycle:
            self._consecutive_same_lane += 1
        else:
            self._consecutive_same_lane = 1

        self.active_lane = lane_name
        self.phase = "GREEN"
        pcu = lane_densities[lane_name].pcu_score if lane_name in lane_densities else 0.0
        assigned_green = self.compute_green_duration(pcu)
        if (
            self.mode == "adaptive"
            and self._emergency_lane != lane_name
            and coordination_context
        ):
            coordination = coordination_context.get(lane_name)
            multiplier = (
                getattr(coordination, "green_multiplier", 1.0)
                if coordination is not None
                else 1.0
            )
            if isinstance(multiplier, (int, float)) and multiplier > 0:
                assigned_green = max(
                    self.min_green_seconds,
                    min(
                        self.max_green_seconds,
                        round(assigned_green * float(multiplier), 1),
                    ),
                )
        self.assigned_green_seconds = assigned_green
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
        self,
        lane_densities: dict[str, LaneDensity],
        coordination_context: dict[str, object] | None = None,
        initial_lane: str | None = None,
    ) -> SignalSnapshot:
        """Initialize GREEN from demand or an explicit shared lane on the first frame."""
        if initial_lane is not None and initial_lane not in self.lane_names:
            raise ValueError("initial_lane must be one of the configured lane names.")
        if not self._initialized_with_density:
            self._initialized_with_density = True
            if initial_lane is not None:
                self._start_green_phase(
                    initial_lane,
                    lane_densities,
                    reason="Shared Initial Lane",
                    increment_cycle=False,
                    coordination_context=coordination_context,
                )
            elif self.mode == "adaptive" and lane_densities:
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
                    busiest,
                    lane_densities,
                    reason=reason,
                    increment_cycle=False,
                    coordination_context=coordination_context,
                )
        return self.snapshot()

    def step(
        self,
        elapsed_seconds: float,
        lane_densities: dict[str, LaneDensity],
        emergency_input: EmergencySignal | None = None,
        coordination_context: dict[str, object] | None = None,
    ) -> SignalSnapshot:
        """Advance signal timers by elapsed_seconds and transition phases if needed."""
        dt = float(elapsed_seconds)
        if not math.isfinite(dt):
            raise ValueError("elapsed_seconds must be finite.")
        dt = max(0.0, dt)
        if not self._initialized_with_density:
            self.initialize_from_densities(
                lane_densities,
                coordination_context=coordination_context,
            )

        self._update_emergency_input(emergency_input)
        while dt > 0.0:
            timeout_remaining = (
                max(0.0, self.emergency_timeout_seconds - self._emergency_elapsed)
                if self._emergency_lane is not None
                else float("inf")
            )
            phase_remaining = max(0.0, self.remaining_seconds)
            step_time = min(dt, timeout_remaining, phase_remaining)
            self.remaining_seconds = round(self.remaining_seconds - step_time, 2)
            dt = max(0.0, dt - step_time)
            if self._emergency_lane is not None:
                self._emergency_elapsed += step_time

            timeout_due = (
                self._emergency_lane is not None
                and self._emergency_elapsed >= self.emergency_timeout_seconds
            )
            if timeout_due:
                self._release_emergency("TIMED_OUT", "emergency_timeout")

            phase_due = self.remaining_seconds <= 0.0
            if not phase_due:
                continue

            if self.phase == "GREEN":
                if self._emergency_lane == self.active_lane:
                    # The emergency timeout, rather than the ordinary green timer,
                    # controls how long this lane stays green.
                    self.remaining_seconds = max(
                        0.01,
                        self.emergency_timeout_seconds - self._emergency_elapsed,
                    )
                elif self._recovering_emergency and self.active_lane == self._recovery_lane:
                    lane_name = self._recovery_lane
                    source = self._emergency_source
                    self._recovering_emergency = False
                    self._recovery_lane = None
                    self._start_yellow(
                        "Emergency Recovery Clearance",
                        emergency_clearance=True,
                        lane_name=lane_name,
                    )
                    self._record_emergency_event(
                        "RECOVERING",
                        "recovery_clearance_started",
                        lane_name,
                        source,
                    )
                elif self.yellow_seconds > 0.0:
                    self._start_yellow(
                        "Emergency Recovery Clearance"
                        if self._emergency_clearance
                        else self.selection_reason
                    )
                elif self.all_red_seconds > 0.0:
                    self.phase = "ALL_RED"
                    self.remaining_seconds = self.all_red_seconds
                else:
                    next_lane, reason = self._select_next_lane(
                        lane_densities,
                        coordination_context=coordination_context,
                    )
                    self._start_green_phase(
                        next_lane,
                        lane_densities,
                        reason=reason,
                        coordination_context=coordination_context,
                    )
            elif self.phase == "YELLOW":
                if self.all_red_seconds > 0.0:
                    self.phase = "ALL_RED"
                    self.remaining_seconds = self.all_red_seconds
                    if self._emergency_clearance:
                        self._record_emergency_event(
                            "ACTIVE",
                            "all_red_clearance_started",
                            self._emergency_clearance_lane,
                        )
                else:
                    next_lane, reason = self._select_next_lane(
                        lane_densities,
                        coordination_context=coordination_context,
                    )
                    self._start_green_phase(
                        next_lane,
                        lane_densities,
                        reason=reason,
                        coordination_context=coordination_context,
                    )
            else:  # ALL_RED
                if self._emergency_lane is not None:
                    next_lane = self._emergency_lane
                    reason = "Emergency Priority"
                else:
                    next_lane, reason = self._select_next_lane(
                        lane_densities,
                        coordination_context=coordination_context,
                    )
                self._start_green_phase(
                    next_lane,
                    lane_densities,
                    reason=reason,
                    coordination_context=coordination_context,
                )
                self._emergency_clearance = False
                self._emergency_clearance_lane = None
                if self._emergency_lane == next_lane:
                    self._record_emergency_event(
                        "ACTIVE", "emergency_green_granted", next_lane
                    )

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
            emergency_lane=self._emergency_lane or self._recovery_lane,
            emergency_status=(
                "ACTIVE"
                if self._emergency_lane is not None
                else "RECOVERING"
                if self._recovering_emergency
                else "INACTIVE"
            ),
            emergency_source=self._emergency_source,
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
