"""
This module implements the prediction logic for a trained image classification
model using test time augmentation (tta) with 5-crop views (corners + center)
and their horizontally flipped versions. The predictions are saved to a CSV file.
"""

import csv
import torch
from tqdm import tqdm
from pathlib import Path
from torch.amp import autocast
from torchvision.transforms import v2

from dataset import get_dataloaders
from model import get_model

from config import PredictionConfig


RESNET_INPUT_SIZE: int = 224
RESIZE_SHORTER_SIDE: int = 256
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]


def _build_five_crop_views(image: torch.Tensor) -> list[torch.Tensor]:
    """
    Generates 5 crop views (4 corners + center) and their horizontally flipped versions
    from the input image tensor for Test-Time Augmentation (TTA).

    Args:
        image: The input image tensor of shape (batch_size, channels, height, width).

    Returns:
        A list of 10 image tensors, each representing a view of the original image.
    """
    _, _, height, width = image.shape
    crop = RESNET_INPUT_SIZE

    top = 0
    left = 0
    bottom = height - crop
    right = width - crop
    center_y = (height - crop) // 2
    center_x = (width - crop) // 2

    base_patches = [
        image[:, :, top : top + crop, left : left + crop],  # top-left
        image[:, :, top : top + crop, right : right + crop],  # top-right
        image[:, :, bottom : bottom + crop, left : left + crop],  # bottom-left
        image[:, :, bottom : bottom + crop, right : right + crop],  # bottom-right
        image[:, :, center_y : center_y + crop, center_x : center_x + crop],  # center
    ]

    views = []
    for patch in base_patches:
        views.append(patch)
        views.append(torch.flip(patch, dims=[3]))
    return views


def predict(config: PredictionConfig) -> None:
    """
    Runs model inference on the test dataset using 5-crop Test-Time Augmentation (TTA).
    Saves the predictions to a CSV file.

    Args:
        config: The prediction configuration containing paths and settings.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalize = v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD).to(device)
    resize_for_tta = v2.Resize(RESIZE_SHORTER_SIDE)

    print(f"Using device: {device}")
    print(f"Loading model from: {config.checkpoint_path}")
    print(f"Model Architecture: {config.model_arch.value}")

    _, _, test_loader, class_names = get_dataloaders(
        config.data_dir,
        batch_size=config.batch_size,
        include_train=False,
        include_val=False,
        include_test=True,
        num_workers=config.num_workers,
    )

    model = get_model(device, config)

    if config.checkpoint_path.exists():
        model.load_state_dict(torch.load(config.checkpoint_path, map_location=device))
        print("Model loaded successfully!")
    else:
        print(f"Error: Checkpoint '{config.checkpoint_path}' not found!")
        return

    model.eval()
    predictions: list[list[str | int]] = []

    if test_loader is None:
        raise ValueError("test_loader is None. Please ensure the test dataset is available.")

    print("Running 5-crop TTA inference (corners + center, with hflip)...")
    with torch.no_grad():
        for inputs, filenames in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(device)
            inputs = resize_for_tta(inputs)

            patch_views = _build_five_crop_views(inputs)
            logits_sum: torch.Tensor | None = None
            with autocast(device_type="cuda", enabled=device.type == "cuda"):
                for view in patch_views:
                    outputs = model(normalize(view))
                    logits_sum = outputs if logits_sum is None else logits_sum + outputs

            outputs = logits_sum / float(len(patch_views))
            _, predicted_indices = outputs.max(1)

            if class_names:
                for idx, file_name in zip(predicted_indices, filenames):
                    predicted_class_name = str(class_names[idx.item()])
                    predictions.append([Path(file_name).stem, predicted_class_name])
            else:
                for idx, file_name in zip(predicted_indices, filenames):
                    predictions.append([Path(file_name).stem, idx.item()])

    with open(config.output_csv, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_name", "pred_label"])
        writer.writerows(predictions)

    print(f"Predictions saved to {config.output_csv} successfully!")
