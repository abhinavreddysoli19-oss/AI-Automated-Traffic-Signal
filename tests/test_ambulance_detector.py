"""Mocked-model tests for custom ambulance detection and safe priority requests."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from src.ambulance_detector import AmbulanceDetector
from src.density_estimator import DensityEstimator
from src.detector import DetectionResult
from src.lane_counter import LaneCounter
from src.signal_controller import SignalController
from src.traffic_analyzer import TrafficAnalyzer


LANES = {
    "North": [[0, 0], [0.45, 0], [0.45, 1], [0, 1]],
    "East": [[0.55, 0], [1, 0], [1, 1], [0.55, 1]],
}


class _Tensor:
    def __init__(self, value: object) -> None:
        self.value = np.asarray(value)

    def cpu(self) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.value


def _prediction(
    bbox: tuple[int, int, int, int] = (10, 10, 40, 70),
    confidence: float = 0.9,
    class_id: int = 0,
) -> SimpleNamespace:
    boxes = SimpleNamespace(
        xyxy=_Tensor([bbox]),
        cls=_Tensor([class_id]),
        conf=_Tensor([confidence]),
    )
    return SimpleNamespace(boxes=boxes)


def _make_detector(
    tmp_path: Path,
    predictions: list[SimpleNamespace],
    *,
    confidence: float = 0.55,
    confirmation_frames: int = 3,
    stale_frames: int = 3,
) -> tuple[AmbulanceDetector, MagicMock]:
    weights = tmp_path / "ambulance.pt"
    weights.write_bytes(b"mock weights")
    model = MagicMock()
    model.names = {0: "ambulance"}
    model.predict.side_effect = [[item] for item in predictions]
    with patch("src.ambulance_detector.YOLO", return_value=model):
        detector = AmbulanceDetector(
            weights,
            confidence_threshold=confidence,
            confirmation_frames=confirmation_frames,
            stale_frames=stale_frames,
        )
    return detector, model


def test_missing_or_incompatible_model_never_falls_back_to_coco(
    tmp_path: Path,
) -> None:
    with patch("src.ambulance_detector.YOLO") as model_loader:
        missing = AmbulanceDetector(tmp_path / "not-trained.pt")
        assert missing.detect(np.zeros((100, 100, 3)), LaneCounter(LANES)).state == (
            "MODEL_UNAVAILABLE"
        )
        model_loader.assert_not_called()

        weights = tmp_path / "vehicle-only.pt"
        weights.write_bytes(b"mock weights")
        model_loader.return_value.names = {2: "car"}
        incompatible = AmbulanceDetector(weights)

    status = incompatible.detect(np.zeros((100, 100, 3)), LaneCounter(LANES))
    assert not status.model_available
    assert status.state == "MODEL_UNAVAILABLE"
    assert "dedicated 'ambulance' class" in str(status.message)
    model_loader.assert_called_once_with(str(weights))


def test_model_load_failure_is_unavailable_and_session_trackers_are_isolated(
    tmp_path: Path,
) -> None:
    weights = tmp_path / "corrupt.pt"
    weights.write_bytes(b"not a checkpoint")
    with patch(
        "src.ambulance_detector.YOLO",
        side_effect=ValueError("invalid checkpoint"),
    ):
        unavailable = AmbulanceDetector(weights)
    assert unavailable.detect(
        np.zeros((100, 100, 3)), LaneCounter(LANES)
    ).state == "MODEL_UNAVAILABLE"
    assert "invalid checkpoint" in str(unavailable.model_error)

    template, model = _make_detector(
        tmp_path,
        [_prediction(), _prediction()],
        confirmation_frames=2,
    )
    session_detector = template.new_session()
    session_detector.detect(np.zeros((100, 100, 3)), LaneCounter(LANES))

    assert session_detector is not template
    assert session_detector.model is model
    assert len(session_detector._tracks) == 1
    assert not template._tracks


def test_confidence_threshold_and_consecutive_frame_confirmation(
    tmp_path: Path,
) -> None:
    low, _ = _make_detector(
        tmp_path,
        [_prediction(confidence=0.54)],
        confidence=0.6,
        confirmation_frames=2,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    lane_counter = LaneCounter(LANES)
    assert low.detect(frame, lane_counter).state == "MONITORING"

    detector, _ = _make_detector(
        tmp_path,
        [_prediction(), _prediction(), _prediction()],
        confirmation_frames=3,
    )
    first = detector.detect(frame, lane_counter)
    second = detector.detect(frame, lane_counter)
    third = detector.detect(frame, lane_counter)

    assert first.state == "POSSIBLE"
    assert second.state == "POSSIBLE"
    assert third.state == "CONFIRMED"
    assert third.consecutive_frames == 3
    assert third.track_id == first.track_id
    assert third.lane_name == "North"
    assert third.request_active


def test_unknown_or_ambiguous_lane_never_guesses(tmp_path: Path) -> None:
    detector, _ = _make_detector(
        tmp_path,
        [_prediction(bbox=(60, 10, 80, 70))] * 2,
        confirmation_frames=2,
    )
    overlapping_lanes = LaneCounter(
        {
            "North": [[0, 0], [0.8, 0], [0.8, 1], [0, 1]],
            "East": [[0.2, 0], [1, 0], [1, 1], [0.2, 1]],
        }
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detector.detect(frame, overlapping_lanes)
    status = detector.detect(frame, overlapping_lanes)

    assert status.state == "LANE_UNCERTAIN"
    assert status.lane_name is None
    assert not status.request_active
    assert status.message


def test_detection_outside_all_lane_polygons_is_not_assigned(
    tmp_path: Path,
) -> None:
    detector, _ = _make_detector(
        tmp_path,
        [_prediction(bbox=(45, 10, 50, 70))] * 2,
        confirmation_frames=2,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    lane_counter = LaneCounter(LANES)

    detector.detect(frame, lane_counter)
    status = detector.detect(frame, lane_counter)

    assert status.state == "LANE_UNCERTAIN"
    assert status.lane_name is None
    assert status.detections[0].lane_status == "outside_lane"
    assert not status.request_active


def test_disappearing_detection_clears_stale_priority_candidate(
    tmp_path: Path,
) -> None:
    no_boxes = SimpleNamespace(boxes=None)
    detector, _ = _make_detector(
        tmp_path,
        [_prediction(), _prediction(), no_boxes, no_boxes],
        confirmation_frames=2,
        stale_frames=2,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    lane_counter = LaneCounter(LANES)
    detector.detect(frame, lane_counter)
    confirmed = detector.detect(frame, lane_counter)
    stale = detector.detect(frame, lane_counter)
    cleared = detector.detect(frame, lane_counter)

    assert confirmed.request_active
    assert stale.state == "STALE"
    assert stale.request_active
    assert cleared.state == "MONITORING"
    assert not cleared.request_active


def test_detection_gap_requires_fresh_consecutive_frame_confirmation(
    tmp_path: Path,
) -> None:
    no_boxes = SimpleNamespace(boxes=None)
    detector, _ = _make_detector(
        tmp_path,
        [_prediction(), _prediction(), _prediction(), no_boxes]
        + [_prediction()] * 3,
        confirmation_frames=3,
        stale_frames=4,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    lane_counter = LaneCounter(LANES)

    confirmed = [detector.detect(frame, lane_counter) for _ in range(3)]
    stale = detector.detect(frame, lane_counter)
    resumed = [detector.detect(frame, lane_counter) for _ in range(3)]

    assert confirmed[-1].state == "CONFIRMED"
    assert stale.state == "STALE"
    assert resumed[0].state == "POSSIBLE"
    assert not resumed[0].request_active
    assert resumed[1].state == "POSSIBLE"
    assert resumed[2].state == "CONFIRMED"


def test_confirmed_ambulance_creates_one_validated_safe_request(
    tmp_path: Path,
) -> None:
    ambulance_detector, _ = _make_detector(
        tmp_path,
        [_prediction(bbox=(60, 10, 80, 70))] * 4,
        confirmation_frames=2,
    )
    vehicle_detector = MagicMock()
    vehicle_detector.detect.return_value = DetectionResult([], {}, 0)
    controller = SignalController(
        lane_names=list(LANES),
        yellow_seconds=1,
        all_red_seconds=1,
        emergency_timeout_seconds=8,
        emergency_recovery_seconds=1,
        junction_id="JUNCTION-2",
    )
    analyzer = TrafficAnalyzer(
        detector=vehicle_detector,
        lane_counter=LaneCounter(LANES),
        density_estimator=DensityEstimator(),
        signal_controller=controller,
        junction_id="JUNCTION-2",
        ambulance_detector=ambulance_detector,
        ambulance_priority_enabled=True,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    first = analyzer.analyze_frame(frame, observed_at=datetime.now(timezone.utc))
    second = analyzer.analyze_frame(frame, observed_at=datetime.now(timezone.utc))
    third = analyzer.analyze_frame(
        frame, elapsed_seconds=1, observed_at=datetime.now(timezone.utc)
    )
    fourth = analyzer.analyze_frame(
        frame, elapsed_seconds=1, observed_at=datetime.now(timezone.utc)
    )

    assert first.ambulance_status is not None
    assert first.ambulance_status.state == "POSSIBLE"
    assert second.ambulance_status is not None
    assert second.ambulance_status.state == "CONFIRMED"
    assert second.signal_snapshot is not None
    assert second.signal_snapshot.phase == "YELLOW"
    assert second.signal_snapshot.active_lane == "North"
    assert third.signal_snapshot is not None
    assert third.signal_snapshot.phase == "ALL_RED"
    assert fourth.signal_snapshot is not None
    assert fourth.signal_snapshot.phase == "GREEN"
    assert fourth.signal_snapshot.active_lane == "East"
    request_events = [
        event
        for analysis in (second, third, fourth)
        for event in analysis.emergency_events
        if event.signal_action == "priority_requested"
    ]
    assert len(request_events) == 1
    assert request_events[0].junction_id == "JUNCTION-2"
    assert request_events[0].priority_lane == "East"
    assert request_events[0].source == "ai_ambulance_detection"
    assert request_events[0].timestamp.tzinfo is not None


def test_ai_priority_timeout_recovers_safely_without_reissuing_same_track(
    tmp_path: Path,
) -> None:
    ambulance_detector, _ = _make_detector(
        tmp_path,
        [_prediction(bbox=(60, 10, 80, 70))] * 6,
        confirmation_frames=1,
        stale_frames=3,
    )
    vehicle_detector = MagicMock()
    vehicle_detector.detect.return_value = DetectionResult([], {}, 0)
    controller = SignalController(
        lane_names=list(LANES),
        yellow_seconds=1,
        all_red_seconds=1,
        emergency_timeout_seconds=3,
        emergency_recovery_seconds=1,
        junction_id="JUNCTION-1",
    )
    analyzer = TrafficAnalyzer(
        detector=vehicle_detector,
        lane_counter=LaneCounter(LANES),
        density_estimator=DensityEstimator(),
        signal_controller=controller,
        ambulance_detector=ambulance_detector,
        ambulance_priority_enabled=True,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    observations = [
        analyzer.analyze_frame(
            frame,
            elapsed_seconds=elapsed,
            observed_at=datetime.now(timezone.utc),
        )
        for elapsed in (0, 1, 1, 1, 1)
    ]

    timeout_events = [
        event
        for analysis in observations
        for event in analysis.emergency_events
        if event.status == "TIMED_OUT"
    ]
    request_events = [
        event
        for analysis in observations
        for event in analysis.emergency_events
        if event.signal_action == "priority_requested"
    ]
    assert len(timeout_events) == 1
    assert len(request_events) == 1
    assert observations[3].signal_snapshot is not None
    assert observations[3].signal_snapshot.emergency_status == "RECOVERING"
    assert observations[3].signal_snapshot.phase == "GREEN"
    assert observations[4].signal_snapshot is not None
    assert observations[4].signal_snapshot.phase == "YELLOW"
    assert observations[4].signal_snapshot.emergency_lane is None
