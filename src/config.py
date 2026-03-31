"""
This file contains the configuration dataclasses for training and prediction.
It defines the parameters and settings that can be easily modified without
changing the core logic of the training and prediction scripts. This includes
paths, hyperparameters, model architecture choices, and device settings.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar
import torch
from torchvision import models

EnumT = TypeVar("EnumT", bound=Enum)


class ResNetArch(str, Enum):
    """
    This enum defines the architecture of the ResNet model.
    """

    RESNET18 = "resnet18"
    RESNET34 = "resnet34"
    RESNET50 = "resnet50"
    RESNET101 = "resnet101"
    RESNET152 = "resnet152"


class OptimizerType(str, Enum):
    """
    Supported optimizer choices for training.
    """

    ADAMW = "adamw"
    SGD = "sgd"


class LRSchedulerType(str, Enum):
    """
    Supported learning-rate scheduler choices for training.
    """

    PLATEAU = "plateau"
    COSINE = "cosine"


ModelBuilder = Callable[..., torch.nn.Module]
"""Type alias for functions that build PyTorch modules."""

RESNET_MODEL_OPTIONS: dict[ResNetArch, ModelBuilder] = {
    ResNetArch.RESNET18: models.resnet18,
    ResNetArch.RESNET34: models.resnet34,
    ResNetArch.RESNET50: models.resnet50,
    ResNetArch.RESNET101: models.resnet101,
    ResNetArch.RESNET152: models.resnet152,
}
"""Dictionary mapping ResNet architectures to their PyTorch builder functions."""

RESNET_WEIGHT_OPTIONS: dict[ResNetArch, Any] = {
    ResNetArch.RESNET18: models.ResNet18_Weights.DEFAULT,
    ResNetArch.RESNET34: models.ResNet34_Weights.DEFAULT,
    ResNetArch.RESNET50: models.ResNet50_Weights.DEFAULT,
    ResNetArch.RESNET101: models.ResNet101_Weights.DEFAULT,
    ResNetArch.RESNET152: models.ResNet152_Weights.DEFAULT,
}
"""Dictionary mapping ResNet architectures to their default ImageNet weights."""


def _coerce_enum(value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    """
    Coerce a string or enum value into the specified Enum type.

    Args:
        value: The value to coerce (either an enum instance or string).
        enum_cls: The Enum class to coerce into.
        field_name: The name of the field (used for error messages).

    Returns:
        The coerced Enum instance.

    Raises:
        TypeError: If the value cannot be coerced into the provided Enum type.
    """
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value.lower())
        except ValueError:
            return enum_cls(value.upper())
    raise TypeError(
        f"{field_name} must be a {enum_cls.__name__} or str, got {type(value).__name__}"
    )


def _require_path(value: object, field_name: str) -> Path:
    """
    Coerce required path-like values to Path and reject empty values.
    Args:
        value: The value to coerce (either an enum instance or string).
        field_name: The name of the field (used for error messages).

    Returns:
        The coerced Path instance.

    Raises:
        TypeError: If the value cannot be coerced into the provided Path type.
    """
    if isinstance(value, Path):
        path = value
    elif isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} cannot be empty")
        path = Path(value)
    else:
        raise TypeError(f"{field_name} must be a str or Path, got {type(value).__name__}")
    return path


def _optional_path(value: object, field_name: str) -> Optional[Path]:
    """
    Try to coerce optional values to Path and reject empty values.
    Args:
        value: The value to coerce (either an enum instance, string, or None).
        field_name: The name of the field (used for error messages).

    Returns:
        The coerced Path instance.

    """
    """Coerce optional path-like values to Path or None."""
    if value is None:
        return None
    return _require_path(value, field_name)


@dataclass
class TrainingConfig:
    """
    This class defines the parameters and settings for the training process.
    """

    data_dir: Path
    epochs: int
    batch_size: int
    learning_rate: float
    save_root_dir: Path
    model_arch: ResNetArch
    num_classes: int
    weights_dir: Path
    resume_checkpoint: Optional[Path] = None

    # DEFAULTS
    num_workers: int = 4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1

    # Augmentation and optimization
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    optimizer_type: OptimizerType = OptimizerType.ADAMW
    lr_scheduler_type: LRSchedulerType = LRSchedulerType.PLATEAU

    def __post_init__(self) -> None:
        """
        Validate and coerce configuration parameters after initialization.
        Ensures paths are properly formatted and enums are correctly typed.
        """
        self.data_dir = _require_path(self.data_dir, "data_dir")
        self.save_root_dir = _require_path(self.save_root_dir, "save_root_dir")
        self.weights_dir = _require_path(self.weights_dir, "weights_dir")
        self.resume_checkpoint = _optional_path(self.resume_checkpoint, "resume_checkpoint")
        self.model_arch = _coerce_enum(self.model_arch, ResNetArch, "model_arch")
        self.optimizer_type = _coerce_enum(self.optimizer_type, OptimizerType, "optimizer_type")
        self.lr_scheduler_type = _coerce_enum(
            self.lr_scheduler_type, LRSchedulerType, "lr_scheduler_type"
        )
        if not torch.cuda.is_available():
            raise RuntimeError("Training requires CUDA, but no GPU was detected.")


@dataclass
class PredictionConfig:
    """
    This class defines the parameters and settings for the prediction process.
    """

    data_dir: Path
    checkpoint_path: Path
    model_arch: ResNetArch
    num_classes: int
    batch_size: int
    output_csv: Path = Path("prediction.csv")
    num_workers: int = 4

    def __post_init__(self) -> None:
        """
        Validate and coerce configuration parameters after initialization.
        Ensures paths are properly formatted and enums are correctly typed.
        """
        self.data_dir = _require_path(self.data_dir, "data_dir")
        self.checkpoint_path = _require_path(self.checkpoint_path, "checkpoint_path")
        self.model_arch = _coerce_enum(self.model_arch, ResNetArch, "model_arch")
        self.output_csv = self.checkpoint_path.parent / "prediction.csv"
