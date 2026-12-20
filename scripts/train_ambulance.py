"""Train and evaluate the dedicated ambulance detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import yaml
from ultralytics import YOLO


DEFAULT_DATASET = Path("data/ambulance_dataset/dataset.yaml")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a YOLOv8 model with the dedicated ambulance class."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--base-model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=Path("runs/ambulance"))
    parser.add_argument("--name", default="train")
    return parser.parse_args(argv)


def validate_dataset_config(dataset_path: Path) -> None:
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Ambulance dataset configuration not found: {dataset_path}"
        )
    with dataset_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Dataset configuration must contain a YAML mapping.")
    names = config.get("names")
    if isinstance(names, dict):
        class_names = [str(name).strip().casefold() for name in names.values()]
    elif isinstance(names, list):
        class_names = [str(name).strip().casefold() for name in names]
    else:
        raise ValueError("Dataset configuration must define class names.")
    if class_names != ["ambulance"]:
        raise ValueError(
            "The ambulance detector requires exactly one class named 'ambulance' "
            "at class ID 0."
        )

    dataset_root = dataset_path.parent / str(config.get("path", "."))
    for split in ("train", "val"):
        image_dir = dataset_root / str(config.get(split, f"images/{split}"))
        label_dir = dataset_root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split '{split}' requires image and label directories: "
                f"{image_dir} and {label_dir}."
            )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs < 1 or args.imgsz < 1 or args.batch < 1:
        raise ValueError("epochs, imgsz, and batch must be positive integers.")
    validate_dataset_config(args.data)

    model = YOLO(args.base_model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
    )
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )
    report = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
