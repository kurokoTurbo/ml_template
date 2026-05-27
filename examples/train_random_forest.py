from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


DEFAULT_OUTPUT_DIR = Path("runs/random_forest")


def train_random_forest(
    *,
    samples: int = 1_000,
    features: int = 20,
    classes: int = 2,
    estimators: int = 100,
    seed: int = 42,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    if samples < classes:
        raise ValueError("samples must be greater than or equal to classes")
    if features < 1:
        raise ValueError("features must be at least 1")
    if classes < 2:
        raise ValueError("classes must be at least 2")
    if classes > 2**features:
        raise ValueError("classes must be less than or equal to 2 ** features")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    informative_features = max(1, min(features, math.ceil(math.log2(classes))))
    x, y = make_classification(
        n_samples=samples,
        n_features=features,
        n_informative=informative_features,
        n_redundant=0,
        n_classes=classes,
        n_clusters_per_class=1,
        random_state=seed,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    classifier = RandomForestClassifier(n_estimators=estimators, random_state=seed)
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)

    report_text = classification_report(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "settings": {
            "samples": samples,
            "features": features,
            "classes": classes,
            "estimators": estimators,
            "seed": seed,
        },
    }

    model_path = output_path / "random_forest.joblib"
    metrics_path = output_path / "metrics.json"
    joblib.dump(classifier, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "model_path": model_path,
        "metrics_path": metrics_path,
        "metrics": metrics,
        "classification_report": report_text,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a random forest on synthetic tabular data.")
    parser.add_argument("--samples", type=int, default=1_000)
    parser.add_argument("--features", type=int, default=20)
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = train_random_forest(
        samples=args.samples,
        features=args.features,
        classes=args.classes,
        estimators=args.estimators,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    print(f"Accuracy: {result['metrics']['accuracy']:.4f}")
    print(result["classification_report"])
    print(f"Saved model to {result['model_path']}")
    print(f"Saved metrics to {result['metrics_path']}")


if __name__ == "__main__":
    main()
