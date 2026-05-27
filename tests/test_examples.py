from __future__ import annotations

from vision_template.checkpoints import read_metrics
from vision_template.trainer import Trainer


def test_synthetic_dense_example_runs_one_epoch(tmp_path) -> None:
    from examples.train_synthetic_dense import build_config

    config = build_config(
        run_name="synthetic-test",
        epochs=1,
        batch_size=16,
        device="cpu",
        checkpoint_dir=str(tmp_path),
    )

    result = Trainer(config).run()

    assert result.epoch == 1
    assert result.global_step == 16
    assert (tmp_path / "synthetic-test" / "latest.pt").exists()
    metrics = read_metrics(tmp_path / "synthetic-test" / "metrics.jsonl")
    assert {metric["type"] for metric in metrics} >= {"train", "val"}


def test_example_factories_are_callable() -> None:
    from examples import finetune_cifar10_resnet, train_synthetic_dense

    assert callable(train_synthetic_dense.create_dataloaders)
    assert callable(train_synthetic_dense.create_model)
    assert callable(finetune_cifar10_resnet.create_dataloaders)
    assert callable(finetune_cifar10_resnet.create_model)


def test_cifar10_dataloader_wiring_uses_configured_limits(tmp_path, monkeypatch) -> None:
    import torch
    from PIL import Image
    from torch.utils.data import Dataset
    from torchvision import datasets

    from examples.finetune_cifar10_resnet import build_config, create_dataloaders

    calls = []

    class FakeCIFAR10(Dataset):
        classes = [str(index) for index in range(10)]

        def __init__(self, root, train, download, transform):
            calls.append({"root": root, "train": train, "download": download})
            self.train = train
            self.transform = transform
            self.targets = [index % 10 for index in range(20 if train else 8)]

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, index):
            value = int(index % 255)
            image = Image.new("RGB", (32, 32), color=(value, value, value))
            if self.transform is not None:
                image = self.transform(image)
            return image, torch.tensor(self.targets[index], dtype=torch.long)

    monkeypatch.setattr(datasets, "CIFAR10", FakeCIFAR10)
    config = build_config(
        data_dir=tmp_path / "cifar10",
        run_name="fake-cifar",
        epochs=1,
        batch_size=2,
        device="cpu",
        checkpoint_dir=str(tmp_path),
        train_limit=5,
        val_limit=3,
        workers=0,
    )

    train_loader, val_loader = create_dataloaders(config)
    train_inputs, train_targets = next(iter(train_loader))
    val_inputs, val_targets = next(iter(val_loader))

    assert len(train_loader.dataset) == 5
    assert len(val_loader.dataset) == 3
    assert train_inputs.shape == (2, 3, 32, 32)
    assert train_targets.shape == (2,)
    assert val_inputs.shape == (2, 3, 32, 32)
    assert val_targets.shape == (2,)
    assert calls == [
        {"root": str(tmp_path / "cifar10"), "train": True, "download": True},
        {"root": str(tmp_path / "cifar10"), "train": False, "download": True},
    ]
