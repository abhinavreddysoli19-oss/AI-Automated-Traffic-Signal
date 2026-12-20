"""Validated input and event types for externally supplied emergency status."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Protocol


EmergencySource = Literal["external", "demo", "ai_ambulance_detection"]


@dataclass(frozen=True)
class EmergencySignal:
    """Current emergency status from a provider; this is not visual detection."""

    active: bool
    lane_name: str | None = None
    source: EmergencySource = "external"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    route_id: str | None = None
    route_junction_ids: tuple[str, ...] = ()
    route_lane_names: tuple[str, ...] = ()
    junction_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.active) is not bool:
            raise ValueError("EmergencySignal.active must be a bool.")
        if self.source not in ("external", "demo", "ai_ambulance_detection"):
            raise ValueError(
                "EmergencySignal.source must be 'external', 'demo', or "
                "'ai_ambulance_detection'."
            )
        if not isinstance(self.timestamp, datetime) or self.timestamp.tzinfo is None:
            raise ValueError("EmergencySignal.timestamp must be timezone-aware.")
        if self.active and (
            not isinstance(self.lane_name, str) or not self.lane_name.strip()
        ):
            raise ValueError("An active EmergencySignal must include a lane_name.")
        if self.lane_name is not None and not isinstance(self.lane_name, str):
            raise ValueError("EmergencySignal.lane_name must be a string or None.")
        if self.junction_id is not None and (
            not isinstance(self.junction_id, str) or not self.junction_id.strip()
        ):
            raise ValueError("EmergencySignal.junction_id must be a non-empty string.")
        if self.route_id is not None:
            if not isinstance(self.route_id, str) or not self.route_id.strip():
                raise ValueError("EmergencySignal.route_id must be non-empty.")
            if len(self.route_junction_ids) != len(self.route_lane_names):
                raise ValueError(
                    "Emergency route junction IDs and lane names must have equal length."
                )


@dataclass(frozen=True)
class EmergencyEvent:
    """Timestamped record of an emergency status or associated signal action."""

    timestamp: datetime
    junction_id: str
    status: str
    priority_lane: str | None
    signal_action: str
    source: str

    def to_record(self) -> dict[str, str | None]:
        """Return a dashboard/CSV-friendly representation."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "junction_id": self.junction_id,
            "emergency_status": self.status,
            "priority_lane": self.priority_lane,
            "signal_action": self.signal_action,
            "source": self.source,
        }


class EmergencySignalProvider(Protocol):
    """Provider contract: return the latest level/status on every frame."""

    def get_signal(self) -> EmergencySignal | None:
        """Return a current signal, or None when the input is lost/unavailable."""
        ...
