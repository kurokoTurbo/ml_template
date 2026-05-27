from __future__ import annotations

import json

from examples import finetune_yolo_coco8
from examples.train_random_forest import train_random_forest


def test_train_random_forest_writes_model_and_metrics(tmp_path) -> None:
    result = train_random_forest(
        samples=120,
        features=8,
        classes=2,
        estimators=5,
        seed=7,
        output_dir=tmp_path,
    )

    assert result["model_path"].exists()
    assert result["metrics_path"].exists()

    metrics = json.loads(result["metrics_path"].read_text(encoding="utf-8"))
    assert isinstance(metrics["accuracy"], float)


def test_finetune_yolo_coco8_uses_configured_training_arguments(monkeypatch, tmp_path) -> None:
    calls = {}

    class FakeYOLO:
        def __init__(self, model: str) -> None:
            calls["model"] = model

        def train(self, **kwargs):
            calls["train_kwargs"] = kwargs
            return {"ok": True}

    monkeypatch.setattr(finetune_yolo_coco8, "YOLO", FakeYOLO)

    result = finetune_yolo_coco8.finetune_yolo_coco8(project=tmp_path)

    assert result == {"ok": True}
    assert calls["model"] == "yolo26n.pt"
    assert calls["train_kwargs"] == {
        "data": "coco8.yaml",
        "epochs": 3,
        "imgsz": 640,
        "batch": 4,
        "device": None,
        "project": str(tmp_path),
        "name": "coco8_finetune",
    }
