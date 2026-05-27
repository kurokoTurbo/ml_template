from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from vision_template.config import TrainerConfig
from vision_template.trainer import Trainer


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def _limited_dataset(dataset, limit: int | None):
    if limit is None:
        return dataset

    from torch.utils.data import Subset

    return Subset(dataset, range(min(limit, len(dataset))))


def create_dataloaders(config: TrainerConfig):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    dataset_kwargs = config.dataset.custom.kwargs
    data_dir = dataset_kwargs.get("data_dir", "data/cifar10")
    train_limit = dataset_kwargs.get("train_limit")
    val_limit = dataset_kwargs.get("val_limit")

    train_transforms = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    val_transforms = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transforms)
    val_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=val_transforms)
    train_dataset = _limited_dataset(train_dataset, None if train_limit is None else int(train_limit))
    val_dataset = _limited_dataset(val_dataset, None if val_limit is None else int(val_limit))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        pin_memory=config.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.workers,
        pin_memory=config.device.startswith("cuda"),
    )
    return train_loader, val_loader


def create_model(config: TrainerConfig):
    import torch
    import torch.nn as nn
    from torchvision import models

    model_kwargs = config.model.kwargs
    num_classes = int(model_kwargs.get("num_classes", 10))
    pretrained = bool(model_kwargs.get("pretrained", True))
    train_layer4_only = bool(model_kwargs.get("train_layer4_only", True))

    if pretrained:
        torch.hub.set_dir(str(Path(config.checkpoint_dir) / "_torch_hub"))
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if train_layer4_only:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        for parameter in model.fc.parameters():
            parameter.requires_grad = True

    return model


def build_config(
    *,
    data_dir: str | Path = "data/cifar10",
    run_name: str = "cifar10-resnet18",
    epochs: int = 3,
    batch_size: int = 64,
    device: str = "auto",
    checkpoint_dir: str = "runs",
    train_limit: int | None = None,
    val_limit: int | None = None,
    workers: int = 2,
) -> TrainerConfig:
    return TrainerConfig(
        run_name=run_name,
        checkpoint_dir=checkpoint_dir,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        workers=workers,
        dataset={
            "mode": "custom",
            "custom": {
                "dataloaders_factory": "examples.finetune_cifar10_resnet:create_dataloaders",
                "kwargs": {
                    "data_dir": str(data_dir),
                    "train_limit": train_limit,
                    "val_limit": val_limit,
                },
            },
        },
        model={
            "factory": "examples.finetune_cifar10_resnet:create_model",
            "kwargs": {
                "num_classes": 10,
                "pretrained": True,
                "train_layer4_only": True,
            },
        },
        optimizer={"name": "adamw", "learning_rate": 1e-4, "weight_decay": 1e-4},
        scheduler={"name": "cosine"},
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-18 on CIFAR-10.")
    parser.add_argument("--data-dir", default="data/cifar10")
    parser.add_argument("--run-name", default="cifar10-resnet18")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-dir", default="runs")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = build_config(
        data_dir=args.data_dir,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
    )
    Trainer(config).run()


if __name__ == "__main__":
    main()
