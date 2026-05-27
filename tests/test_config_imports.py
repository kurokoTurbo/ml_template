from __future__ import annotations

import pytest
from pydantic import ValidationError

from vision_template.config import DatasetMode, TrainerConfig
from vision_template.imports import call_factory, load_import_path


def test_config_defaults_are_valid() -> None:
    config = TrainerConfig()

    assert config.run_name == "default"
    assert config.dataset.mode == DatasetMode.IMAGEFOLDER
    assert config.optimizer.learning_rate == 1e-3


def test_config_rejects_missing_custom_factory() -> None:
    with pytest.raises(ValidationError):
        TrainerConfig(dataset={"mode": "custom", "custom": {"dataloaders_factory": ""}})


def test_import_path_resolution_and_zero_arg_call() -> None:
    factory = load_import_path("tests.factories:zero_arg_factory")

    assert call_factory(factory, TrainerConfig()) == "ok"


def test_import_path_requires_callable() -> None:
    with pytest.raises(TypeError):
        load_import_path("vision_template:__version__")
