from __future__ import annotations

from vision_template.checkpoints import load_checkpoint, read_metrics
from vision_template.config import TrainerConfig
from vision_template.trainer import Trainer


def trainer_config(tmp_path, **overrides):
    data = {
        "run_name": "tiny",
        "checkpoint_dir": str(tmp_path),
        "device": "cpu",
        "epochs": 1,
        "batch_size": 2,
        "workers": 0,
        "dataset": {"mode": "custom", "custom": {"dataloaders_factory": "tests.factories:create_dataloaders"}},
        "model": {"factory": "tests.factories:create_model"},
        "loss": {"factory": "tests.factories:create_loss"},
        "optimizer": {"name": "sgd", "learning_rate": 0.05},
    }
    data.update(overrides)
    return TrainerConfig(**data)


def test_trainer_runs_one_epoch_and_writes_artifacts(tmp_path) -> None:
    config = trainer_config(tmp_path)
    result = Trainer(config).run()
    run_dir = tmp_path / "tiny"

    assert result.global_step == 2
    assert (run_dir / "config.json").exists()
    assert (run_dir / "latest.pt").exists()
    assert (run_dir / "best.pt").exists()
    metrics = read_metrics(run_dir / "metrics.jsonl")
    assert {metric["type"] for metric in metrics} >= {"train", "val"}


def test_trainer_resumes_from_checkpoint(tmp_path) -> None:
    first = trainer_config(tmp_path, epochs=1)
    Trainer(first).run()

    second = trainer_config(
        tmp_path,
        epochs=2,
        resume_checkpoint=str(tmp_path / "tiny" / "latest.pt"),
    )
    result = Trainer(second).run()
    checkpoint = load_checkpoint(tmp_path / "tiny" / "latest.pt")

    assert result.global_step == 4
    assert checkpoint["epoch"] == 2
    assert checkpoint["global_step"] == 4
