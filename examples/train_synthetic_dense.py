from __future__ import annotations

import argparse
from collections.abc import Sequence

from vision_template.config import TrainerConfig
from vision_template.trainer import Trainer


DEFAULT_INPUT_DIM = 20
DEFAULT_HIDDEN_DIM = 64
DEFAULT_NUM_CLASSES = 3
DEFAULT_TRAIN_SIZE = 256
DEFAULT_VAL_SIZE = 96


def _classification_tensors(size: int, *, seed: int, input_dim: int, num_classes: int):
    import torch

    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(size, input_dim, generator=generator)
    weights = torch.randn(input_dim, num_classes, generator=generator)
    bias = torch.linspace(-0.3, 0.3, num_classes)
    logits = inputs @ weights + bias
    targets = logits.argmax(dim=1).to(torch.long)
    return inputs, targets


def create_dataloaders(config: TrainerConfig):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    dataset_kwargs = config.dataset.custom.kwargs
    input_dim = int(dataset_kwargs.get("input_dim", DEFAULT_INPUT_DIM))
    num_classes = int(dataset_kwargs.get("num_classes", DEFAULT_NUM_CLASSES))
    train_size = int(dataset_kwargs.get("train_size", DEFAULT_TRAIN_SIZE))
    val_size = int(dataset_kwargs.get("val_size", DEFAULT_VAL_SIZE))

    train_inputs, train_targets = _classification_tensors(
        train_size,
        seed=config.seed,
        input_dim=input_dim,
        num_classes=num_classes,
    )
    val_inputs, val_targets = _classification_tensors(
        val_size,
        seed=config.seed + 1,
        input_dim=input_dim,
        num_classes=num_classes,
    )
    train_generator = torch.Generator().manual_seed(config.seed)

    train_loader = DataLoader(
        TensorDataset(train_inputs, train_targets),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        generator=train_generator,
    )
    val_loader = DataLoader(
        TensorDataset(val_inputs, val_targets),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
    )
    return train_loader, val_loader


def create_model(config: TrainerConfig):
    import torch.nn as nn

    model_kwargs = config.model.kwargs
    input_dim = int(model_kwargs.get("input_dim", DEFAULT_INPUT_DIM))
    hidden_dim = int(model_kwargs.get("hidden_dim", DEFAULT_HIDDEN_DIM))
    num_classes = int(model_kwargs.get("num_classes", DEFAULT_NUM_CLASSES))

    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_classes),
    )


def build_config(
    *,
    run_name: str = "synthetic-dense",
    epochs: int = 5,
    batch_size: int = 32,
    device: str = "auto",
    checkpoint_dir: str = "runs",
) -> TrainerConfig:
    return TrainerConfig(
        run_name=run_name,
        checkpoint_dir=checkpoint_dir,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        workers=0,
        dataset={
            "mode": "custom",
            "custom": {
                "dataloaders_factory": "examples.train_synthetic_dense:create_dataloaders",
                "kwargs": {
                    "input_dim": DEFAULT_INPUT_DIM,
                    "num_classes": DEFAULT_NUM_CLASSES,
                    "train_size": DEFAULT_TRAIN_SIZE,
                    "val_size": DEFAULT_VAL_SIZE,
                },
            },
        },
        model={
            "factory": "examples.train_synthetic_dense:create_model",
            "kwargs": {
                "input_dim": DEFAULT_INPUT_DIM,
                "hidden_dim": DEFAULT_HIDDEN_DIM,
                "num_classes": DEFAULT_NUM_CLASSES,
            },
        },
        optimizer={"name": "adamw", "learning_rate": 1e-3, "weight_decay": 1e-4},
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a dense network on deterministic synthetic data.")
    parser.add_argument("--run-name", default="synthetic-dense")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-dir", default="runs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = build_config(
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )
    Trainer(config).run()


if __name__ == "__main__":
    main()
