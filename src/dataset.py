"""
Dataset loading and image transform pipeline.

CPU handles decode/resize/tensor conversion.
GPU handles train/eval post-processing for training.
"""

from pathlib import Path
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2


RESNET_INPUT_SIZE = 224
RESIZE_SHORTER_SIDE = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TestDataset(Dataset):
    """
    This class defines how to load the test dataset. Our test dataset
    doesn't have labels, so we just return the image and its filename.
    """

    def __init__(
        self,
        img_dir: Path,
        transform: Optional[Callable[[Image.Image], Tensor]] = None,
    ) -> None:
        """Build a dataset for unlabeled test images.

        Args:
            img_dir: Directory containing test images.
            transform: Optional transform pipeline applied to each image.
        """
        self.img_dir = img_dir
        self.img_paths = sorted(
            [p for p in self.img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        self.transform = transform

    def __len__(self) -> int:
        """Return number of test images."""
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> tuple[Tensor, str]:
        """Load one image and return tensor plus original filename."""
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, img_path.name


def get_dataloaders(
    data_dir: Path,
    batch_size: int,
    include_train: bool = True,
    include_val: bool = True,
    include_test: bool = True,
    num_workers: int = 4,
) -> tuple[
    Optional[DataLoader],
    Optional[DataLoader],
    Optional[DataLoader],
    Optional[list[str]],
]:
    """
    Create train/validation/test dataloaders using the project preprocessing.
    Args:
        data_dir: Path to the dataset
        batch_size: Batch size for DataLoader
        include_train: Whether to include the training dataset
        include_val: Whether to include the validation dataset
        include_test: Whether to include the test dataset
        num_workers: Number of workers to use

    Returns:
        Tuple of optional loaders and discovered class names.
    """
    train_transforms = _build_prep_transforms()
    val_transforms = _build_val_prep_transforms()

    train_loader = None
    val_loader = None
    test_loader = None
    class_names = None

    if include_train:
        train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transforms)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        class_names = train_dataset.classes

    if include_val:
        val_dataset = datasets.ImageFolder(data_dir / "val", transform=val_transforms)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        if class_names is None:
            class_names = val_dataset.classes

    if include_test:
        test_dataset = TestDataset(data_dir / "test", transform=_build_test_prep_transforms())
        test_loader = DataLoader(
            test_dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True
        )

    if class_names is None and include_test:
        train_dir = data_dir / "train"
        if train_dir.is_dir():
            classes = [d.name for d in train_dir.iterdir() if d.is_dir()]
            classes.sort()
            class_names = classes

    return train_loader, val_loader, test_loader, class_names


def get_gpu_transforms(
    mixup_alpha: float,
    cutmix_alpha: float,
    num_classes: int,
) -> tuple[nn.Module, nn.Module]:
    """Create GPU-side train and validation transform modules.

    Args:
        mixup_alpha: MixUp alpha; disabled at 0.
        cutmix_alpha: CutMix alpha; disabled at 0.
        num_classes: Number of classes for mixed-label transforms.

    Returns:
        A tuple containing (train_transforms, val_transforms).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("GPU transforms require CUDA, but no GPU was detected.")

    gpu_device = torch.device("cuda")
    mixup_cutmix_list = []
    if mixup_alpha > 0:
        mixup_cutmix_list.append(v2.MixUp(alpha=mixup_alpha, num_classes=num_classes))
    if cutmix_alpha > 0:
        mixup_cutmix_list.append(v2.CutMix(alpha=cutmix_alpha, num_classes=num_classes))

    if len(mixup_cutmix_list) == 2:
        mixup_or_cutmix = v2.RandomChoice(mixup_cutmix_list)
    elif len(mixup_cutmix_list) == 1:
        mixup_or_cutmix = mixup_cutmix_list[0]
    else:
        mixup_or_cutmix = None

    gpu_train_transforms = GPUTrainTransform(mixup_or_cutmix=mixup_or_cutmix).to(gpu_device)
    gpu_val_transforms = v2.Compose(
        [
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    ).to(gpu_device)

    return gpu_train_transforms, gpu_val_transforms


def _build_prep_transforms() -> v2.Compose:
    """Build CPU-side train/val preprocessing: resize then random crop to 224."""
    return v2.Compose(
        [
            v2.Resize(RESIZE_SHORTER_SIDE),
            v2.RandomCrop(RESNET_INPUT_SIZE),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


def _build_val_prep_transforms() -> v2.Compose:
    """Build deterministic CPU-side validation preprocessing."""
    return v2.Compose(
        [
            v2.Resize(RESIZE_SHORTER_SIDE),
            v2.CenterCrop(RESNET_INPUT_SIZE),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


def _build_test_prep_transforms() -> v2.Compose:
    """Build CPU-side preprocessing for test-time 5-crop inference."""
    return v2.Compose(
        [
            v2.Resize(RESIZE_SHORTER_SIDE),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


class GPUTrainTransform(nn.Module):
    """GPU-side train transforms: crop/augment/normalize + optional MixUp/CutMix."""

    def __init__(self, mixup_or_cutmix: Optional[nn.Module] = None) -> None:
        """Initialize runtime image transforms and optional mixed-label transform."""
        super().__init__()
        self.image_transforms = v2.Compose(
            [
                v2.RandomHorizontalFlip(),
                v2.AutoAugment(v2.AutoAugmentPolicy.IMAGENET),
                v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self.mixup_or_cutmix = mixup_or_cutmix

    def forward(
        self, inputs: Tensor, labels: Optional[Tensor] = None
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        """Apply image transforms and optional MixUp/CutMix to a training batch."""
        inputs = self.image_transforms(inputs)
        if labels is None or self.mixup_or_cutmix is None:
            return inputs if labels is None else (inputs, labels)
        return self.mixup_or_cutmix(inputs, labels)
