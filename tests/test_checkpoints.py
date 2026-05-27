from __future__ import annotations

from vision_template.checkpoints import load_checkpoint, save_checkpoint
from vision_template.components import build_model, build_optimizer
from vision_template.config import TrainerConfig


def custom_config(tmp_path):
    return TrainerConfig(
        run_name="checkpoint-test",
        checkpoint_dir=str(tmp_path),
        dataset={"mode": "custom", "custom": {"dataloaders_factory": "tests.factories:create_dataloaders"}},
        model={"factory": "tests.factories:create_model"},
        loss={"factory": "tests.factories:create_loss"},
        batch_size=2,
        workers=0,
    )


def test_checkpoint_round_trip_restores_training_fields(tmp_path) -> None:
    import torch

    config = custom_config(tmp_path)
    model = build_model(config, train_loader=None)
    optimizer = build_optimizer(config, model.parameters())
    before = torch.get_rng_state().clone()

    save_checkpoint(
        tmp_path / "checkpoint.pt",
        config=config,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=3,
        global_step=12,
        best_metric=0.25,
    )
    loaded = load_checkpoint(tmp_path / "checkpoint.pt")

    assert loaded["epoch"] == 3
    assert loaded["global_step"] == 12
    assert loaded["best_metric"] == 0.25
    assert "model" in loaded
    assert "optimizer" in loaded
    assert "rng_state" in loaded
    assert torch.equal(loaded["rng_state"]["torch"], before)
