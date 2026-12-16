"""Unit tests for Stage 2 YOLO vehicle detection and video processing."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.detector import Detection, DetectionResult, VehicleDetector, process_video


def _make_mock_yolo_result(boxes_data: list[tuple[list[float], int, float]]) -> MagicMock:
    """Create a minimal mock matching Ultralytics Boxes output."""
    result = MagicMock()
    if not boxes_data:
        result.boxes = None
        return result

    xyxy = np.array([item[0] for item in boxes_data], dtype=float)
    cls_ids = np.array([item[1] for item in boxes_data], dtype=int)
    confs = np.array([item[2] for item in boxes_data], dtype=float)

    boxes = MagicMock()
    boxes.xyxy.cpu.return_value.numpy.return_value = xyxy
    boxes.cls.cpu.return_value.numpy.return_value = cls_ids
    boxes.conf.cpu.return_value.numpy.return_value = confs
    result.boxes = boxes
    return result


def test_detector_filters_and_counts_vehicles(tmp_path: Path) -> None:
    """Detector should map COCO vehicle IDs, compute bottom_center, and count by class."""
    model_file = tmp_path / "yolov8n.pt"
    model_file.write_bytes(b"test weights")
    with patch("src.detector.YOLO") as mock_yolo_cls:
        mock_model = mock_yolo_cls.return_value
        mock_model.predict.return_value = [
            _make_mock_yolo_result(
                [
                    ([10, 20, 110, 120], 2, 0.91),   # car
                    ([150, 40, 190, 100], 3, 0.84),  # motorcycle
                    ([200, 10, 340, 160], 5, 0.76),  # bus
                    ([10, 10, 50, 50], 0, 0.99),     # person (ignored)
                ]
            )
        ]

        detector = VehicleDetector(model_path=model_file, confidence_threshold=0.35)
        frame = np.zeros((240, 400, 3), dtype=np.uint8)
        result = detector.detect(frame)

        assert result.total_count == 3
        assert result.counts_by_class == {"car": 1, "motorcycle": 1, "bus": 1, "truck": 0}
        assert result.detections[0].bottom_center == (60, 120)


def test_missing_yolov8n_weights_are_downloaded_once(tmp_path: Path) -> None:
    """Missing default weights should be acquired once and then loaded."""
    model_file = tmp_path / "yolov8n.pt"

    def download_weights(path: str) -> str:
        Path(path).write_bytes(b"test weights")
        return path

    with (
        patch("src.detector.attempt_download_asset", side_effect=download_weights) as download,
        patch("src.detector.YOLO") as mock_yolo_cls,
    ):
        detector = VehicleDetector(model_path=model_file)
        VehicleDetector(model_path=model_file)

    download.assert_called_once_with(str(model_file))
    mock_yolo_cls.assert_any_call(str(model_file))
    assert detector.model_path == model_file


def test_missing_yolov8n_weights_report_download_failure(tmp_path: Path) -> None:
    """A failed weight download should explain how to recover."""
    model_file = tmp_path / "yolov8n.pt"
    with (
        patch("src.detector.attempt_download_asset", side_effect=ConnectionError("offline")),
        patch("src.detector.YOLO") as mock_yolo_cls,
    ):
        with pytest.raises(RuntimeError, match="Unable to download YOLOv8n weights"):
            VehicleDetector(model_path=model_file)

    mock_yolo_cls.assert_not_called()


def test_existing_weights_skip_download(tmp_path: Path) -> None:
    """A locally available weights file should be reused without downloading."""
    model_file = tmp_path / "custom.pt"
    model_file.write_bytes(b"test weights")

    with (
        patch("src.detector.attempt_download_asset") as download,
        patch("src.detector.YOLO"),
    ):
        VehicleDetector(model_path=model_file)

    download.assert_not_called()


def test_missing_custom_weights_raise_actionable_error(tmp_path: Path) -> None:
    """Missing non-default weights should fail clearly without trying a download."""
    model_file = tmp_path / "custom.pt"

    with (
        patch("src.detector.attempt_download_asset") as download,
        pytest.raises(FileNotFoundError, match="YOLO model weights not found"),
    ):
        VehicleDetector(model_path=model_file)

    download.assert_not_called()


def test_annotate_frame_draws_without_mutating_input(tmp_path: Path) -> None:
    """annotate_frame should return an annotated copy leaving input untouched."""
    model_file = tmp_path / "yolov8n.pt"
    model_file.write_bytes(b"test weights")
    with patch("src.detector.YOLO"):
        detector = VehicleDetector(model_path=model_file)

    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    result = DetectionResult(
        detections=[
            Detection(
                class_id=7,
                label="truck",
                confidence=0.88,
                bbox=(30, 40, 140, 130),
                bottom_center=(85, 130),
            )
        ],
        counts_by_class={"car": 0, "motorcycle": 0, "bus": 0, "truck": 1},
        total_count=1,
    )

    annotated = detector.annotate_frame(frame, result)
    assert annotated.shape == frame.shape
    assert np.sum(frame) == 0
    assert np.sum(annotated) > 0


def test_process_video_reads_and_writes_mp4(tmp_path: Path) -> None:
    """process_video should read a synthetic .mp4, run detector, and save output."""
    input_video = tmp_path / "synthetic.mp4"
    output_video = tmp_path / "annotated.mp4"

    writer = cv2.VideoWriter(
        str(input_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 240),
    )
    for _ in range(4):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    model_file = tmp_path / "yolov8n.pt"
    model_file.write_bytes(b"test weights")
    with patch("src.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.predict.return_value = [
            _make_mock_yolo_result([([20, 30, 100, 110], 2, 0.90)])
        ]
        detector = VehicleDetector(model_path=model_file)
        summary = process_video(
            video_path=input_video,
            detector=detector,
            resize_width=320,
            frame_skip=2,
            display=False,
            output_path=output_video,
        )

    assert summary["frames_read"] == 4
    assert summary["frames_processed"] == 2
    assert summary["max_vehicles_in_frame"] == 1
    assert output_video.exists()
    assert output_video.stat().st_size > 0


def test_process_video_respects_max_frames(tmp_path: Path) -> None:
    """process_video should stop after reading exactly max_frames frames."""
    input_video = tmp_path / "synthetic_limit.mp4"
    writer = cv2.VideoWriter(
        str(input_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 240),
    )
    for _ in range(6):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    model_file = tmp_path / "yolov8n.pt"
    model_file.write_bytes(b"test weights")
    with patch("src.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.predict.return_value = [_make_mock_yolo_result([])]
        detector = VehicleDetector(model_path=model_file)
        summary = process_video(
            video_path=input_video,
            detector=detector,
            frame_skip=1,
            display=False,
            max_frames=3,
        )

    assert summary["frames_read"] == 3
    assert summary["frames_processed"] == 3


def test_process_video_missing_file_raises(tmp_path: Path) -> None:
    """Missing input video should raise a clear FileNotFoundError."""
    model_file = tmp_path / "yolov8n.pt"
    model_file.write_bytes(b"test weights")
    with patch("src.detector.YOLO"):
        detector = VehicleDetector(model_path=model_file)
    with pytest.raises(FileNotFoundError):
        process_video("nonexistent_traffic.mp4", detector=detector, display=False)
