""" """

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
from config import (
    PredictionConfig,
    RESNET_MODEL_OPTIONS,
    RESNET_WEIGHT_OPTIONS,
    ResNetArch,
    TrainingConfig,
)


def get_model(
    device: torch.device,
    config: Union[TrainingConfig, PredictionConfig],
) -> nn.Module:
    """
    Create a ResNet model using values from the config dataclass.
    Args:
        device: torch.device
        config: TrainingConfig or PredictionConfig

    Returns:
        A PyTorch nn.Module representing the ResNet model.
    """
    model_arch: ResNetArch = config.model_arch
    num_classes: int = config.num_classes
    weights_dir: Optional[Path] = getattr(config, "weights_dir", None)

    print(f"Initializing {model_arch.value} model...")

    if weights_dir:
        print(f"Setting torch cache dir to: {weights_dir}")
        torch.hub.set_dir(weights_dir)

    model_fn = RESNET_MODEL_OPTIONS[model_arch]
    weights_enum = RESNET_WEIGHT_OPTIONS[model_arch]
    model = model_fn(weights=weights_enum)

    if hasattr(model, "fc"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise AttributeError("Model architecture does not have 'fc' layer as expected for ResNet.")

    model = model.to(device)
    return model
