from __future__ import annotations

import time


def create_dataloaders(config):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    inputs = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    return loader, loader


def create_slow_dataloaders(config):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class SlowDataset(Dataset):
        def __len__(self):
            return 32

        def __getitem__(self, index):
            time.sleep(0.01)
            return torch.ones(4, dtype=torch.float32), torch.tensor(index % 2, dtype=torch.long)

    loader = DataLoader(SlowDataset(), batch_size=config.batch_size, shuffle=False)
    return loader, loader


def create_model(config):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


def create_loss(config):
    import torch.nn as nn

    return nn.CrossEntropyLoss()


def zero_arg_factory():
    return "ok"
