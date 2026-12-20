"""Tests for ambulance training configuration without starting a training run."""

from pathlib import Path

import pytest

from scripts.train_ambulance import DEFAULT_DATASET, parse_args, validate_dataset_config


def test_repository_dataset_layout_is_valid_for_training() -> None:
    validate_dataset_config(DEFAULT_DATASET)


def test_training_options_are_configurable() -> None:
    args = parse_args(
        [
            "--epochs",
            "25",
            "--imgsz",
            "480",
            "--batch",
            "4",
            "--device",
            "0",
        ]
    )

    assert (args.epochs, args.imgsz, args.batch, args.device) == (
        25,
        480,
        4,
        "0",
    )


def test_dataset_rejects_non_ambulance_classes(tmp_path: Path) -> None:
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: car\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="exactly one class named 'ambulance'"):
        validate_dataset_config(dataset)
