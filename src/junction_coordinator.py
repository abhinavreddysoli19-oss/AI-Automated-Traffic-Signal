"""In-process communication and coordination for multiple traffic junctions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
from typing import Iterable, Mapping

from src.density_estimator import DensityEstimator, LaneDensity
from src.emergency_detection import EmergencySignal
from src.signal_controller import SignalController, SignalSnapshot


@dataclass(frozen=True)
class JunctionConfig:
    """Validated configuration for one independent junction."""

    junction_id: str
    lanes: dict[str, list[list[float]]]
    signal: dict[str, object] = field(default_factory=dict)
    prediction: dict[str, object] = field(default_factory=dict)
    emergency: dict[str, object] = field(default_factory=dict)
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.junction_id, str) or not self.junction_id.strip():
            raise ValueError("junction_id must be a non-empty string.")
        if not self.lanes:
            raise ValueError(
                f"Junction {self.junction_id.strip()} must define at least one lane."
            )
        normalized_lanes: dict[str, list[list[float]]] = {}
        for lane_name, polygon in self.lanes.items():
            if not isinstance(lane_name, str) or not lane_name.strip():
                raise ValueError(
                    f"Junction {self.junction_id.strip()} has an invalid lane name."
                )
            if not isinstance(polygon, list) or len(polygon) < 3:
                raise ValueError(
                    f"Lane {lane_name} at junction {self.junction_id.strip()} "
                    "must contain at least three polygon points."
                )
            normalized_lanes[lane_name.strip()] = polygon
        object.__setattr__(self, "junction_id", self.junction_id.strip())
        object.__setattr__(self, "lanes", normalized_lanes)


@dataclass(frozen=True)
class RoadConnection:
    """A configured road link from an outgoing lane to a downstream junction."""

    from_junction: str
    from_lane: str
    to_junction: str
    to_lane: str
    capacity_pcu: float
    max_age_seconds: float = 10.0

    def __post_init__(self) -> None:
        names = (self.from_junction, self.from_lane, self.to_junction, self.to_lane)
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Road connection junction and lane names must be non-empty.")
        for name, value in (
            ("capacity_pcu", self.capacity_pcu),
            ("max_age_seconds", self.max_age_seconds),
        ):
            if (
                isinstance(value, bool)
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"Road connection {name} must be finite and positive.")
        object.__setattr__(self, "from_junction", self.from_junction.strip())
        object.__setattr__(self, "from_lane", self.from_lane.strip())
        object.__setattr__(self, "to_junction", self.to_junction.strip())
        object.__setattr__(self, "to_lane", self.to_lane.strip())
        object.__setattr__(self, "capacity_pcu", float(self.capacity_pcu))
        object.__setattr__(self, "max_age_seconds", float(self.max_age_seconds))


@dataclass(frozen=True)
class JunctionDemandSnapshot:
    """Timestamped traffic and signal status published by one junction."""

    junction_id: str
    timestamp: datetime
    lane_densities: dict[str, LaneDensity]
    lane_forecasts: dict[str, object]
    signal_snapshot: SignalSnapshot | None

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise ValueError("Demand snapshot timestamp must be timezone-aware.")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("Demand snapshot timestamp must be timezone-aware.")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))
        object.__setattr__(self, "lane_densities", dict(self.lane_densities))
        object.__setattr__(self, "lane_forecasts", dict(self.lane_forecasts))


@dataclass(frozen=True)
class CoordinationSnapshot:
    """Downstream adjustment for a junction lane."""

    lane_name: str
    downstream_junction_id: str | None
    downstream_lane: str | None
    downstream_status: str
    downstream_pcu: float | None
    green_multiplier: float
    reason: str


@dataclass(frozen=True)
class EmergencyRoute:
    """Ordered external emergency route with no simultaneous activation."""

    route_id: str
    junction_ids: tuple[str, ...]
    lane_names: tuple[str, ...]
    source: str = "external"
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:
        if not isinstance(self.route_id, str) or not self.route_id.strip():
            raise ValueError("Emergency route route_id must be non-empty.")
        if not self.junction_ids or len(self.junction_ids) != len(self.lane_names):
            raise ValueError("Emergency route must contain a lane for every junction.")
        if len(set(self.junction_ids)) != len(self.junction_ids):
            raise ValueError("Emergency route junction IDs must be unique.")
        if any(not name.strip() for name in self.junction_ids):
            raise ValueError("Emergency route junction IDs must be non-empty.")
        if any(not name.strip() for name in self.lane_names):
            raise ValueError("Emergency route lane names must be non-empty.")
        if self.source not in (
            "external",
            "demo",
            "ai_ambulance_detection",
        ):
            raise ValueError(
                "Emergency route source must be external, demo, or "
                "ai_ambulance_detection."
            )
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("Emergency route timestamp must be timezone-aware.")
        object.__setattr__(self, "route_id", self.route_id.strip())
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))


@dataclass(frozen=True)
class EmergencyArrivalUpdate:
    """Validated progress update that may advance an emergency route."""

    route_id: str
    arrived_junction_id: str
    timestamp: datetime
    source: str = "external"

    def __post_init__(self) -> None:
        if not isinstance(self.route_id, str) or not self.route_id.strip():
            raise ValueError("Arrival route_id must be non-empty.")
        if not isinstance(self.arrived_junction_id, str) or not self.arrived_junction_id.strip():
            raise ValueError("Arrival arrived_junction_id must be non-empty.")
        if self.source not in (
            "external",
            "demo",
            "ai_ambulance_detection",
        ):
            raise ValueError(
                "Arrival source must be external, demo, or ai_ambulance_detection."
            )
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("Arrival timestamp must be timezone-aware.")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))


@dataclass(frozen=True)
class EmergencyRouteStatus:
    """Structured dashboard-safe view of emergency route progress."""

    route_id: str
    status: str
    current_junction_id: str | None
    current_lane: str | None
    remaining_junction_ids: tuple[str, ...]
    passed_junction_ids: tuple[str, ...]
    source: str
    updated_at: datetime


@dataclass(frozen=True)
class JunctionSnapshot:
    """Complete status snapshot for a single junction."""

    junction_id: str
    enabled: bool
    lane_densities: dict[str, LaneDensity]
    lane_forecasts: dict[str, object]
    signal_snapshot: SignalSnapshot | None
    communication_status: str
    coordination: dict[str, CoordinationSnapshot]
    emergency_route_status: EmergencyRouteStatus | None
    error: str | None = None


class JunctionCommunicationBus:
    """Thread-compatible in-process exchange of timestamped junction snapshots."""

    def __init__(self) -> None:
        self._snapshots: dict[str, JunctionDemandSnapshot] = {}

    def publish(self, snapshot: JunctionDemandSnapshot) -> None:
        existing = self._snapshots.get(snapshot.junction_id)
        if existing is not None and snapshot.timestamp < existing.timestamp:
            return
        self._snapshots[snapshot.junction_id] = snapshot

    def get(self, junction_id: str) -> JunctionDemandSnapshot | None:
        return self._snapshots.get(junction_id)


def load_junction_configs(config: Mapping[str, object]) -> dict[str, JunctionConfig]:
    """Parse the legacy or multi-junction configuration format."""
    raw_junctions = config.get("junctions")
    if raw_junctions is None:
        emergency = config.get("emergency", {})
        junction_id = str(
            emergency.get("junction_id", "JUNCTION-1")
        ) if isinstance(emergency, Mapping) else "JUNCTION-1"
        lanes = config.get("lanes", {})
        if not isinstance(lanes, Mapping) or not lanes:
            raise ValueError("Legacy configuration must define at least one lane.")
        return {
            junction_id: JunctionConfig(
                junction_id=junction_id,
                lanes=dict(lanes),
                signal=dict(config.get("signal", {})) if isinstance(config.get("signal"), Mapping) else {},
                prediction=dict(config.get("prediction", {})) if isinstance(config.get("prediction"), Mapping) else {},
                emergency=dict(emergency) if isinstance(emergency, Mapping) else {},
            )
        }
    if not isinstance(raw_junctions, Mapping) or not raw_junctions:
        raise ValueError("junctions must be a non-empty mapping.")
    if len(raw_junctions) < 3:
        raise ValueError("At least three junction configurations are required.")

    result: dict[str, JunctionConfig] = {}
    for raw_id, raw_config in raw_junctions.items():
        if not isinstance(raw_config, Mapping):
            raise ValueError(f"Configuration for junction {raw_id} must be a mapping.")
        junction_id = str(raw_id).strip()
        lanes = raw_config.get("lanes")
        if not isinstance(lanes, Mapping) or not lanes:
            raise ValueError(f"Junction {junction_id} must define at least one lane.")
        result[junction_id] = JunctionConfig(
            junction_id=junction_id,
            lanes=dict(lanes),
            signal=dict(raw_config.get("signal", {})) if isinstance(raw_config.get("signal"), Mapping) else {},
            prediction=dict(raw_config.get("prediction", {})) if isinstance(raw_config.get("prediction"), Mapping) else {},
            emergency=dict(raw_config.get("emergency", {})) if isinstance(raw_config.get("emergency"), Mapping) else {},
            enabled=bool(raw_config.get("enabled", True)),
        )
    return result


def load_road_connections(
    config: Mapping[str, object],
    junction_configs: Mapping[str, JunctionConfig],
) -> tuple[RoadConnection, ...]:
    """Validate and construct configured road links."""
    raw_connections = config.get("road_connections", [])
    if not isinstance(raw_connections, list):
        raise ValueError("road_connections must be a list.")
    connections: list[RoadConnection] = []
    seen: set[tuple[str, str, str, str]] = set()
    for index, raw in enumerate(raw_connections):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Road connection {index} must be a mapping.")
        try:
            connection = RoadConnection(
                from_junction=str(raw["from_junction"]),
                from_lane=str(raw["from_lane"]),
                to_junction=str(raw["to_junction"]),
                to_lane=str(raw["to_lane"]),
                capacity_pcu=float(raw["capacity_pcu"]),
                max_age_seconds=float(raw.get("max_age_seconds", 10.0)),
            )
        except KeyError as exc:
            raise ValueError(
                f"Road connection {index} is missing {exc.args[0]}."
            ) from exc
        if connection.from_junction not in junction_configs:
            raise ValueError(
                f"Road connection {index} references unknown from_junction "
                f"{connection.from_junction}."
            )
        if connection.to_junction not in junction_configs:
            raise ValueError(
                f"Road connection {index} references unknown to_junction "
                f"{connection.to_junction}."
            )
        if connection.from_lane not in junction_configs[connection.from_junction].lanes:
            raise ValueError(
                f"Road connection {index} references unknown from_lane "
                f"{connection.from_lane}."
            )
        if connection.to_lane not in junction_configs[connection.to_junction].lanes:
            raise ValueError(
                f"Road connection {index} references unknown to_lane "
                f"{connection.to_lane}."
            )
        key = (
            connection.from_junction,
            connection.from_lane,
            connection.to_junction,
            connection.to_lane,
        )
        if key in seen:
            raise ValueError(f"Duplicate road connection: {key}.")
        seen.add(key)
        connections.append(connection)
    return tuple(connections)


class JunctionCoordinator:
    """Evaluate downstream congestion and emergency route progress."""

    def __init__(
        self,
        junction_configs: Mapping[str, JunctionConfig],
        connections: Iterable[RoadConnection] = (),
        bus: JunctionCommunicationBus | None = None,
        downstream_moderate_threshold: float = 0.70,
        downstream_severe_threshold: float = 1.25,
    ) -> None:
        self.junction_configs = dict(junction_configs)
        self.connections = tuple(connections)
        self.bus = bus or JunctionCommunicationBus()
        self.downstream_moderate_threshold = float(downstream_moderate_threshold)
        self.downstream_severe_threshold = float(downstream_severe_threshold)
        self._routes: dict[str, EmergencyRoute] = {}
        self._route_status: dict[str, EmergencyRouteStatus] = {}
        self._passed_by_route: dict[str, tuple[str, ...]] = {}

    def publish(
        self,
        junction_id: str,
        lane_densities: Mapping[str, LaneDensity],
        lane_forecasts: Mapping[str, object],
        signal_snapshot: SignalSnapshot | None,
        timestamp: datetime | None = None,
    ) -> JunctionDemandSnapshot:
        snapshot = JunctionDemandSnapshot(
            junction_id=junction_id,
            timestamp=timestamp or datetime.now(timezone.utc),
            lane_densities=dict(lane_densities),
            lane_forecasts=dict(lane_forecasts),
            signal_snapshot=signal_snapshot,
        )
        self.bus.publish(snapshot)
        return snapshot

    def coordination_for(
        self,
        junction_id: str,
        as_of: datetime | None = None,
    ) -> dict[str, CoordinationSnapshot]:
        now = as_of or datetime.now(timezone.utc)
        result: dict[str, CoordinationSnapshot] = {}
        for connection in self.connections:
            if connection.from_junction != junction_id:
                continue
            downstream = self.bus.get(connection.to_junction)
            if downstream is None:
                result[connection.from_lane] = CoordinationSnapshot(
                    lane_name=connection.from_lane,
                    downstream_junction_id=connection.to_junction,
                    downstream_lane=connection.to_lane,
                    downstream_status="UNAVAILABLE",
                    downstream_pcu=None,
                    green_multiplier=1.0,
                    reason="Downstream data unavailable",
                )
                continue
            age = (now - downstream.timestamp).total_seconds()
            density = downstream.lane_densities.get(connection.to_lane)
            if age < 0 or age > connection.max_age_seconds or density is None:
                result[connection.from_lane] = CoordinationSnapshot(
                    lane_name=connection.from_lane,
                    downstream_junction_id=connection.to_junction,
                    downstream_lane=connection.to_lane,
                    downstream_status="STALE" if age >= 0 else "INVALID_TIME",
                    downstream_pcu=(
                        density.pcu_score if density is not None else None
                    ),
                    green_multiplier=1.0,
                    reason="Downstream data stale or unavailable",
                )
                continue

            pcu_ratio = density.pcu_score / connection.capacity_pcu
            if pcu_ratio >= self.downstream_severe_threshold:
                multiplier = 0.50
                status = "SEVERE"
                reason = "Severe downstream congestion"
            elif pcu_ratio >= self.downstream_moderate_threshold:
                multiplier = 0.75
                status = "HIGH"
                reason = "High downstream congestion"
            else:
                multiplier = 1.0
                status = "AVAILABLE"
                reason = "Downstream congestion within capacity"
            result[connection.from_lane] = CoordinationSnapshot(
                lane_name=connection.from_lane,
                downstream_junction_id=connection.to_junction,
                downstream_lane=connection.to_lane,
                downstream_status=status,
                downstream_pcu=density.pcu_score,
                green_multiplier=multiplier,
                reason=reason,
            )
        return result

    def communication_status(
        self,
        junction_id: str,
        as_of: datetime | None = None,
    ) -> str:
        outgoing = [
            connection
            for connection in self.connections
            if connection.from_junction == junction_id
        ]
        if not outgoing:
            return "NO_ROAD_CONNECTIONS"
        now = as_of or datetime.now(timezone.utc)
        statuses: list[str] = []
        for connection in outgoing:
            downstream = self.bus.get(connection.to_junction)
            if downstream is None:
                statuses.append("UNAVAILABLE")
                continue
            age = (now - downstream.timestamp).total_seconds()
            if age < 0 or age > connection.max_age_seconds:
                statuses.append("STALE")
            else:
                statuses.append("AVAILABLE")
        if "AVAILABLE" in statuses and "STALE" not in statuses and "UNAVAILABLE" not in statuses:
            return "AVAILABLE"
        if "AVAILABLE" in statuses:
            return "PARTIAL"
        if "STALE" in statuses:
            return "STALE"
        return "UNAVAILABLE"

    def add_route(self, route: EmergencyRoute) -> EmergencyRouteStatus:
        for junction_id in route.junction_ids:
            if junction_id not in self.junction_configs:
                raise ValueError(
                    f"Emergency route references unknown junction {junction_id}."
                )
        if route.route_id in self._routes:
            raise ValueError(f"Emergency route {route.route_id} already exists.")
        self._routes[route.route_id] = route
        self._passed_by_route[route.route_id] = ()
        lane_names = dict(zip(route.junction_ids, route.lane_names))
        status = EmergencyRouteStatus(
            route_id=route.route_id,
            status="ACTIVE",
            current_junction_id=route.junction_ids[0],
            current_lane=lane_names[route.junction_ids[0]],
            remaining_junction_ids=route.junction_ids[1:],
            passed_junction_ids=(),
            source=route.source,
            updated_at=route.timestamp,
        )
        self._route_status[route.route_id] = status
        return status

    def route_status(self, route_id: str) -> EmergencyRouteStatus | None:
        return self._route_status.get(route_id)

    def active_routes_for(self, junction_id: str) -> tuple[EmergencyRouteStatus, ...]:
        return tuple(
            status
            for status in self._route_status.values()
            if status.status == "ACTIVE"
            and status.current_junction_id == junction_id
        )

    def apply_arrival(
        self,
        update: EmergencyArrivalUpdate,
    ) -> EmergencyRouteStatus:
        route = self._routes.get(update.route_id)
        if route is None:
            raise ValueError(f"Unknown emergency route {update.route_id}.")
        if update.source != route.source:
            raise ValueError("Arrival update source does not match the route.")
        current = self._route_status[update.route_id]
        if current.status != "ACTIVE":
            raise ValueError(f"Emergency route {update.route_id} is not active.")
        if update.timestamp < current.updated_at:
            raise ValueError(
                "Arrival update timestamp cannot precede the current route progress."
            )
        if update.arrived_junction_id != current.current_junction_id:
            raise ValueError(
                f"Arrival update {update.arrived_junction_id} does not match "
                f"current junction {current.current_junction_id}."
            )

        passed = self._passed_by_route[update.route_id] + (update.arrived_junction_id,)
        self._passed_by_route[update.route_id] = passed
        route_index = route.junction_ids.index(update.arrived_junction_id)
        next_index = route_index + 1
        if next_index >= len(route.junction_ids):
            status = EmergencyRouteStatus(
                route_id=route.route_id,
                status="COMPLETED",
                current_junction_id=None,
                current_lane=None,
                remaining_junction_ids=(),
                passed_junction_ids=passed,
                source=route.source,
                updated_at=update.timestamp,
            )
        else:
            lane_names = dict(zip(route.junction_ids, route.lane_names))
            next_id = route.junction_ids[next_index]
            status = EmergencyRouteStatus(
                route_id=route.route_id,
                status="ACTIVE",
                current_junction_id=next_id,
                current_lane=lane_names[next_id],
                remaining_junction_ids=route.junction_ids[next_index + 1 :],
                passed_junction_ids=passed,
                source=route.source,
                updated_at=update.timestamp,
            )
        self._route_status[route.route_id] = status
        return status

    def cancel_route(
        self,
        route_id: str,
        timestamp: datetime | None = None,
        reason: str = "CANCELLED",
    ) -> EmergencyRouteStatus:
        route = self._routes.get(route_id)
        if route is None:
            raise ValueError(f"Unknown emergency route {route_id}.")
        current = self._route_status[route_id]
        status = EmergencyRouteStatus(
            route_id=route_id,
            status=reason,
            current_junction_id=None,
            current_lane=None,
            remaining_junction_ids=(),
            passed_junction_ids=self._passed_by_route.get(route_id, ()) ,
            source=current.source,
            updated_at=timestamp or datetime.now(timezone.utc),
        )
        self._route_status[route_id] = status
        return status


class JunctionRuntime:
    """Independent signal runtime for a single junction."""

    def __init__(
        self,
        junction_id: str,
        signal_controller: SignalController,
        density_estimator: DensityEstimator | None = None,
        congestion_predictor: object | None = None,
        traffic_analyzer: object | None = None,
    ) -> None:
        if not isinstance(junction_id, str) or not junction_id.strip():
            raise ValueError("JunctionRuntime junction_id must be non-empty.")
        if signal_controller.junction_id != junction_id:
            raise ValueError(
                "JunctionRuntime and SignalController junction_id must match."
            )
        self.junction_id = junction_id.strip()
        self.signal_controller = signal_controller
        self.density_estimator = density_estimator or DensityEstimator()
        self.congestion_predictor = congestion_predictor
        self.traffic_analyzer = traffic_analyzer
        self.last_observation_at: datetime | None = None
        self.last_lane_densities: dict[str, LaneDensity] = {}
        self.last_lane_forecasts: dict[str, object] = {}
        self.last_error: str | None = None

    def step(
        self,
        elapsed_seconds: float,
        lane_densities: dict[str, LaneDensity],
        emergency_input: EmergencySignal | None = None,
        observed_at: datetime | None = None,
        coordination_context: dict[str, CoordinationSnapshot] | None = None,
    ) -> tuple[SignalSnapshot, list[object]]:
        timestamp = observed_at or datetime.now(timezone.utc)
        forecasts: dict[str, object] = {}
        evaluations: list[object] = []
        if self.congestion_predictor is not None:
            forecasts, evaluations = self.congestion_predictor.observe_and_predict(
                lane_densities,
                timestamp,
            )
        snapshot = self.signal_controller.step(
            elapsed_seconds,
            lane_densities,
            emergency_input=emergency_input,
            coordination_context=coordination_context,
        )
        self.last_observation_at = timestamp
        self.last_lane_densities = dict(lane_densities)
        self.last_lane_forecasts = forecasts
        self.last_error = None
        return snapshot, evaluations


class JunctionManager:
    """Own independent runtimes and isolate failures between them."""

    def __init__(
        self,
        junction_configs: Mapping[str, JunctionConfig] | None = None,
        runtimes: Mapping[str, JunctionRuntime] | None = None,
        connections: Iterable[RoadConnection] = (),
    ) -> None:
        self.junction_configs = dict(junction_configs or {})
        self.runtimes = dict(runtimes or {})
        self.bus = JunctionCommunicationBus()
        self.coordinator = JunctionCoordinator(
            self.junction_configs,
            connections=connections,
            bus=self.bus,
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, object],
    ) -> "JunctionManager":
        """Build three-or-more independent runtimes from a configuration mapping."""
        junction_configs = load_junction_configs(config)
        connections = load_road_connections(config, junction_configs)
        runtimes: dict[str, JunctionRuntime] = {}
        for junction_id, junction_config in junction_configs.items():
            if not junction_config.enabled:
                continue
            signal_config = junction_config.signal
            emergency_config = junction_config.emergency
            controller = SignalController(
                lane_names=list(junction_config.lanes.keys()),
                min_green_seconds=float(signal_config.get("min_green_seconds", 10)),
                max_green_seconds=float(signal_config.get("max_green_seconds", 60)),
                base_green_seconds=float(signal_config.get("base_green_seconds", 10)),
                seconds_per_pcu=float(signal_config.get("seconds_per_pcu", 1.8)),
                yellow_seconds=float(signal_config.get("yellow_seconds", 3)),
                all_red_seconds=float(signal_config.get("all_red_seconds", 1)),
                fixed_timer_seconds=float(signal_config.get("fixed_timer_seconds", 30)),
                max_skipped_cycles=signal_config.get("max_skipped_cycles"),
                mode=str(signal_config.get("mode", "adaptive")),
                emergency_timeout_seconds=float(
                    emergency_config.get("timeout_seconds", 120)
                ),
                emergency_recovery_seconds=float(
                    emergency_config.get("recovery_green_seconds", 5)
                ),
                emergency_input_max_age_seconds=float(
                    emergency_config.get("input_max_age_seconds", 5)
                ),
                junction_id=junction_id,
            )
            runtimes[junction_id] = JunctionRuntime(
                junction_id=junction_id,
                signal_controller=controller,
            )
        return cls(
            junction_configs=junction_configs,
            runtimes=runtimes,
            connections=connections,
        )

    @property
    def routes(self) -> JunctionCoordinator:
        return self.coordinator

    def step_junction(
        self,
        junction_id: str,
        elapsed_seconds: float,
        lane_densities: dict[str, LaneDensity],
        emergency_input: EmergencySignal | None = None,
        observed_at: datetime | None = None,
    ) -> JunctionSnapshot:
        runtime = self.runtimes.get(junction_id)
        if runtime is None:
            return JunctionSnapshot(
                junction_id=junction_id,
                enabled=False,
                lane_densities={},
                lane_forecasts={},
                signal_snapshot=None,
                communication_status="UNAVAILABLE",
                coordination={},
                emergency_route_status=None,
                error="No runtime configured.",
            )
        try:
            coordination = self.coordinator.coordination_for(
                junction_id,
                as_of=observed_at,
            )
            # A route remains active only at its current junction.
            route_statuses = self.coordinator.active_routes_for(junction_id)
            route_input = emergency_input
            if route_statuses:
                route_status = route_statuses[0]
                route_input = EmergencySignal(
                    active=True,
                    lane_name=route_status.current_lane,
                    source=route_status.source,
                    timestamp=observed_at or datetime.now(timezone.utc),
                    route_id=route_status.route_id,
                    route_junction_ids=(
                        (route_status.current_junction_id,)
                        if route_status.current_junction_id is not None
                        else ()
                    ),
                    route_lane_names=(
                        (route_status.current_lane,)
                        if route_status.current_lane is not None
                        else ()
                    ),
                    junction_id=route_status.current_junction_id,
                )
            else:
                route_statuses = ()
                route_status = None

            signal_snapshot, _ = runtime.step(
                elapsed_seconds,
                lane_densities,
                emergency_input=route_input,
                observed_at=observed_at,
                coordination_context=coordination,
            )
            lane_forecasts = runtime.last_lane_forecasts
            snapshot = self.coordinator.publish(
                junction_id,
                lane_densities,
                lane_forecasts,
                signal_snapshot,
                timestamp=observed_at,
            )
            return JunctionSnapshot(
                junction_id=junction_id,
                enabled=self.junction_configs.get(junction_id, JunctionConfig(
                    junction_id=junction_id,
                    lanes={"Lane": [[0, 0], [1, 0], [1, 1]]},
                    enabled=True,
                )).enabled,
                lane_densities=dict(lane_densities),
                lane_forecasts=dict(lane_forecasts),
                signal_snapshot=signal_snapshot,
                communication_status=self.coordinator.communication_status(
                    junction_id,
                    as_of=observed_at,
                ),
                coordination=coordination,
                emergency_route_status=(
                    route_status
                    if route_statuses
                    else self._route_status_for_runtime(junction_id)
                ),
            )
        except Exception as exc:
            runtime.last_error = str(exc)
            return JunctionSnapshot(
                junction_id=junction_id,
                enabled=True,
                lane_densities=dict(runtime.last_lane_densities),
                lane_forecasts=dict(runtime.last_lane_forecasts),
                signal_snapshot=runtime.signal_controller.snapshot(),
                communication_status="FAILED",
                coordination={},
                emergency_route_status=self._route_status_for_runtime(junction_id),
                error=str(exc),
            )

    def step_all(
        self,
        lane_densities_by_junction: Mapping[str, dict[str, LaneDensity]],
        elapsed_seconds: float,
        emergency_inputs: Mapping[str, EmergencySignal] | None = None,
        observed_at: datetime | None = None,
    ) -> dict[str, JunctionSnapshot]:
        results: dict[str, JunctionSnapshot] = {}
        for junction_id in self.runtimes:
            lane_densities = lane_densities_by_junction.get(junction_id, {})
            emergency_input = (
                emergency_inputs.get(junction_id)
                if emergency_inputs is not None
                else None
            )
            results[junction_id] = self.step_junction(
                junction_id,
                elapsed_seconds,
                lane_densities,
                emergency_input=emergency_input,
                observed_at=observed_at,
            )
        return results

    def add_route(self, route: EmergencyRoute) -> EmergencyRouteStatus:
        return self.coordinator.add_route(route)

    def apply_route_arrival(
        self,
        update: EmergencyArrivalUpdate,
    ) -> EmergencyRouteStatus:
        return self.coordinator.apply_arrival(update)

    def cancel_route(
        self,
        route_id: str,
        timestamp: datetime | None = None,
    ) -> EmergencyRouteStatus:
        return self.coordinator.cancel_route(route_id, timestamp=timestamp)

    def _route_status_for_runtime(
        self,
        junction_id: str,
    ) -> EmergencyRouteStatus | None:
        statuses = [
            status
            for status in self.coordinator._route_status.values()
            if status.status == "ACTIVE"
            and (
                status.current_junction_id == junction_id
                or junction_id in status.passed_junction_ids
            )
        ]
        return statuses[0] if statuses else None


# Compatibility name for callers that prefer an explicit multi-junction term.
MultiJunctionManager = JunctionManager
