from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "yolo26n.pt"
DEFAULT_DATASET = "coco8.yaml"
DEFAULT_PROJECT = Path("runs/yolo")
DEFAULT_RUN_NAME = "coco8_finetune"

YOLO: Any | None = None


def get_yolo_class() -> Any:
    global YOLO
    if YOLO is None:
        from ultralytics import YOLO as imported_yolo

        YOLO = imported_yolo
    return YOLO


def finetune_yolo_coco8(
    *,
    model: str = DEFAULT_MODEL,
    dataset_yaml: str = DEFAULT_DATASET,
    epochs: int = 3,
    imgsz: int = 640,
    batch: int = 4,
    device: str | None = None,
    project: Path | str = DEFAULT_PROJECT,
    name: str = DEFAULT_RUN_NAME,
) -> Any:
    yolo_model = get_yolo_class()(model)
    return yolo_model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project),
        name=name,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune an Ultralytics YOLO model on COCO8.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset-yaml", default=DEFAULT_DATASET)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=DEFAULT_RUN_NAME)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    finetune_yolo_coco8(
        model=args.model,
        dataset_yaml=args.dataset_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
