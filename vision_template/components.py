from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from vision_template.config import DatasetMode, OptimizerName, SchedulerName, TrainerConfig
from vision_template.imports import call_factory, load_import_path


def seed_everything(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def build_dataloaders(config: TrainerConfig) -> tuple[Any, Any]:
    if config.dataset.mode == DatasetMode.CUSTOM:
        factory = load_import_path(config.dataset.custom.dataloaders_factory)
        result = call_factory(factory, config)
        if isinstance(result, dict):
            return result["train"], result.get("val")
        return result[0], result[1] if len(result) > 1 else None

    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    imagefolder = config.dataset.imagefolder
    train_transforms: list[Any] = [
        transforms.Resize((imagefolder.image_size, imagefolder.image_size)),
    ]
    if imagefolder.augment:
        train_transforms.append(transforms.RandomHorizontalFlip())
    train_transforms.extend([transforms.ToTensor()])
    val_transforms: list[Any] = [
        transforms.Resize((imagefolder.image_size, imagefolder.image_size)),
        transforms.ToTensor(),
    ]
    if imagefolder.normalize:
        normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        train_transforms.append(normalize)
        val_transforms.append(normalize)

    train_dataset = datasets.ImageFolder(imagefolder.train_dir, transform=transforms.Compose(train_transforms))
    val_dataset = datasets.ImageFolder(imagefolder.val_dir, transform=transforms.Compose(val_transforms))
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=imagefolder.shuffle,
        num_workers=config.workers,
    )
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.workers)
    return train_loader, val_loader


def infer_num_classes(config: TrainerConfig, train_loader: Any) -> int:
    if config.dataset.imagefolder.num_classes:
        return config.dataset.imagefolder.num_classes
    dataset = getattr(train_loader, "dataset", None)
    classes = getattr(dataset, "classes", None)
    if classes is not None:
        return len(classes)
    targets = getattr(dataset, "targets", None)
    if targets:
        return max(targets) + 1
    return int(config.model.kwargs.get("num_classes", 2))


def build_model(config: TrainerConfig, train_loader: Any) -> Any:
    if config.model.factory:
        return call_factory(load_import_path(config.model.factory), config)

    import torch.nn as nn
    from torchvision import models

    num_classes = infer_num_classes(config, train_loader)
    name = config.model.name
    kwargs = {"weights": None, **config.model.kwargs}
    if not hasattr(models, name):
        raise ValueError(f"Unknown torchvision model: {name}")
    model = getattr(models, name)(**kwargs)
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif hasattr(model, "classifier"):
        classifier = model.classifier
        if isinstance(classifier, nn.Linear):
            model.classifier = nn.Linear(classifier.in_features, num_classes)
        elif isinstance(classifier, nn.Sequential):
            layers = list(classifier.children())
            for index in range(len(layers) - 1, -1, -1):
                if isinstance(layers[index], nn.Linear):
                    layers[index] = nn.Linear(layers[index].in_features, num_classes)
                    model.classifier = nn.Sequential(*layers)
                    break
            else:
                raise ValueError(f"Cannot replace classifier for model: {name}")
    else:
        raise ValueError(f"Cannot replace classifier for model: {name}")
    return model


def build_loss(config: TrainerConfig) -> Any:
    if config.loss.factory:
        return call_factory(load_import_path(config.loss.factory), config)
    import torch.nn as nn

    if config.loss.name == "cross_entropy":
        return nn.CrossEntropyLoss(**config.loss.kwargs)
    if config.loss.name == "mse":
        return nn.MSELoss(**config.loss.kwargs)
    raise ValueError(f"Unknown built-in loss: {config.loss.name}")


def build_optimizer(config: TrainerConfig, parameters: Iterable[Any]) -> Any:
    import torch.optim as optim

    options = {
        "lr": config.optimizer.learning_rate,
        "weight_decay": config.optimizer.weight_decay,
    }
    if config.optimizer.name == OptimizerName.ADAM:
        return optim.Adam(parameters, **options)
    if config.optimizer.name == OptimizerName.ADAMW:
        return optim.AdamW(parameters, **options)
    if config.optimizer.name == OptimizerName.SGD:
        return optim.SGD(parameters, momentum=config.optimizer.momentum, **options)
    raise ValueError(f"Unknown optimizer: {config.optimizer.name}")


def build_scheduler(config: TrainerConfig, optimizer: Any) -> Any | None:
    import torch.optim.lr_scheduler as schedulers

    if config.scheduler.name == SchedulerName.NONE:
        return None
    if config.scheduler.name == SchedulerName.STEP:
        return schedulers.StepLR(optimizer, step_size=config.scheduler.step_size, gamma=config.scheduler.gamma)
    if config.scheduler.name == SchedulerName.COSINE:
        return schedulers.CosineAnnealingLR(optimizer, T_max=config.epochs)
    raise ValueError(f"Unknown scheduler: {config.scheduler.name}")
