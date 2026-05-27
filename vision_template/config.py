from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class DatasetMode(StrEnum):
    IMAGEFOLDER = "imagefolder"
    CUSTOM = "custom"


class OptimizerName(StrEnum):
    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"


class SchedulerName(StrEnum):
    NONE = "none"
    STEP = "step"
    COSINE = "cosine"


class ImageFolderConfig(BaseModel):
    train_dir: str = "data/train"
    val_dir: str = "data/val"
    image_size: int = Field(default=224, ge=16)
    augment: bool = True
    shuffle: bool = True
    normalize: bool = True
    num_classes: int | None = Field(default=None, ge=1)


class CustomDatasetConfig(BaseModel):
    dataloaders_factory: str = ""
    kwargs: dict[str, Any] = Field(default_factory=dict)


class DatasetConfig(BaseModel):
    mode: DatasetMode = DatasetMode.IMAGEFOLDER
    imagefolder: ImageFolderConfig = Field(default_factory=ImageFolderConfig)
    custom: CustomDatasetConfig = Field(default_factory=CustomDatasetConfig)

    @model_validator(mode="after")
    def validate_selected_mode(self) -> "DatasetConfig":
        if self.mode == DatasetMode.IMAGEFOLDER:
            if not self.imagefolder.train_dir:
                raise ValueError("imagefolder.train_dir is required")
            if not self.imagefolder.val_dir:
                raise ValueError("imagefolder.val_dir is required")
        if self.mode == DatasetMode.CUSTOM and not self.custom.dataloaders_factory:
            raise ValueError("custom.dataloaders_factory is required")
        return self


class ModelConfig(BaseModel):
    name: str = "resnet18"
    factory: str = ""
    kwargs: dict[str, Any] = Field(default_factory=dict)


class LossConfig(BaseModel):
    name: str = "cross_entropy"
    factory: str = ""
    kwargs: dict[str, Any] = Field(default_factory=dict)


class OptimizerConfig(BaseModel):
    name: OptimizerName = OptimizerName.ADAMW
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    momentum: float = Field(default=0.9, ge=0)


class SchedulerConfig(BaseModel):
    name: SchedulerName = SchedulerName.NONE
    step_size: int = Field(default=10, ge=1)
    gamma: float = Field(default=0.1, gt=0)


class RuntimeHyperparameters(BaseModel):
    learning_rate: float | None = Field(default=None, gt=0)
    weight_decay: float | None = Field(default=None, ge=0)
    momentum: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_non_empty(self) -> "RuntimeHyperparameters":
        if self.learning_rate is None and self.weight_decay is None and self.momentum is None:
            raise ValueError("At least one runtime hyperparameter is required")
        return self


class TrainerConfig(BaseModel):
    run_name: str = "default"
    seed: int = 42
    device: str = "auto"
    epochs: int = Field(default=5, ge=1)
    batch_size: int = Field(default=32, ge=1)
    workers: int = Field(default=2, ge=0)
    checkpoint_dir: str = "runs"
    resume_checkpoint: str = ""
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)

    @field_validator("run_name")
    @classmethod
    def validate_run_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("run_name cannot be empty")
        if any(part in value for part in ("/", "\\", "..")):
            raise ValueError("run_name must be a simple directory name")
        return value

    @property
    def run_dir(self) -> Path:
        return Path(self.checkpoint_dir) / self.run_name


class StatusSnapshot(BaseModel):
    status: Literal["idle", "running", "paused", "stopping", "stopped", "completed", "failed"]
    run_name: str | None = None
    epoch: int = 0
    global_step: int = 0
    latest_train_loss: float | None = None
    latest_val_loss: float | None = None
    learning_rate: float | None = None
    weight_decay: float | None = None
    momentum: float | None = None
    message: str = ""
