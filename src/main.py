"""
This is the main program, executed for training and predict, it uses an argparse for this end.
"""

import argparse
from pathlib import Path
from typing import Union

from train import train_model
from predict import predict
from config import (
    TrainingConfig,
    PredictionConfig,
    ResNetArch,
    OptimizerType,
    LRSchedulerType,
)

# DEFAULTS
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "datasets"
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 0.001
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_CHECKPOINT_NAME = "best_model.pth"
DEFAULT_SAVE_NAME = "run"
DEFAULT_CHECKPOINT_PATH = MODELS_DIR / DEFAULT_CHECKPOINT_NAME
DEFAULT_MODEL_ARCH = ResNetArch.RESNET50.value
DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "pre_trained_models"
DEFAULT_NUM_CLASSES = 100
DEFAULT_NUM_WORKERS = 4
DEFAULT_OPT = OptimizerType.ADAMW.value
DEFAULT_SCHED = LRSchedulerType.PLATEAU.value


def _checkpoint_in_models(path_value: Union[str, Path]) -> Path:
    """
    Resolve bare checkpoint names into models/ and add .pth if missing.
    Args:
        path_value: The checkpoint path provided by the user, which can be a bare name 
            or a full path.

    Returns:
        A Path object pointing to the resolved checkpoint file.
    """
    path = Path(path_value)

    # Bare name: store in models/, defaulting to .pth extension.
    if path.parent == Path("."):
        filename = path.name if path.suffix else f"{path.name}.pth"
        return MODELS_DIR / filename

    return path


def _save_name_in_models(name_value: Union[str, Path]) -> Path:
    """
    Resolve a run-group name into a directory under models/.
    Args:
        name_value: The name of the run group provided by the user, which can be a simple name 
            or a path.

    Returns:
        A Path object pointing to the directory where the run should be saved.
    """
    path = Path(name_value)
    folder_name = path.stem if path.suffix else path.name
    if not folder_name:
        folder_name = DEFAULT_SAVE_NAME
    return MODELS_DIR / folder_name


def main():
    """
    Orchestrates training or prediction using an argparse CLI.
    Supports subcommands for 'train' and 'predict' with various
    configurable options.
    """
    parser = argparse.ArgumentParser(description="ResNet Image Classification CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to dataset directory"
    )
    train_parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of epochs")
    train_parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size"
    )
    train_parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Learning rate")
    train_parser.add_argument(
        "--resume", type=Path, default=None, help="Path to checkpoint to resume from (optional)"
    )
    train_parser.add_argument(
        "--save-name",
        dest="save_name",
        type=str,
        default=DEFAULT_SAVE_NAME,
        help="Name of the folder inside models/ where run_YYYYMMDD_HHMMSS is created",
    )
    train_parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ARCH,
        choices=[a.value for a in ResNetArch],
        help=f"ResNet model architecture (default: {DEFAULT_MODEL_ARCH})",
    )
    train_parser.add_argument(
        "--num-classes", type=int, default=DEFAULT_NUM_CLASSES, help="Number of classes"
    )
    train_parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help="Directory for pretrained weights",
    )
    train_parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of data loading workers",
    )
    train_parser.add_argument(
        "--optimizer",
        type=str,
        default=DEFAULT_OPT,
        choices=[o.value for o in OptimizerType],
        help="Optimizer type",
    )
    train_parser.add_argument(
        "--scheduler",
        type=str,
        default=DEFAULT_SCHED,
        choices=[s.value for s in LRSchedulerType],
        help="LR Scheduler",
    )
    train_parser.add_argument(
        "--mixup", type=float, default=0.0, help="MixUp alpha (0.0 to disable)"
    )
    train_parser.add_argument(
        "--cutmix", type=float, default=0.0, help="CutMix alpha (0.0 to disable)"
    )

    predict_parser = subparsers.add_parser("predict", help="Run inference on test data")
    predict_parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to dataset directory"
    )
    predict_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Checkpoint name or path (bare names go to models/)",
    )
    predict_parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size"
    )
    predict_parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ARCH,
        choices=[a.value for a in ResNetArch],
        help="ResNet model architecture used in checkpoint",
    )
    predict_parser.add_argument(
        "--num-classes", type=int, default=DEFAULT_NUM_CLASSES, help="Number of classes"
    )
    predict_parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of data loading workers",
    )

    args = parser.parse_args()

    if args.command == "train":
        save_root_dir = _save_name_in_models(args.save_name)
        resume_path = _checkpoint_in_models(args.resume) if args.resume else None
        save_root_dir.mkdir(parents=True, exist_ok=True)

        config = TrainingConfig(
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            save_root_dir=save_root_dir,
            model_arch=args.model,
            num_classes=args.num_classes,
            weights_dir=args.weights_dir,
            resume_checkpoint=resume_path,
            num_workers=args.num_workers,
            optimizer_type=args.optimizer,
            lr_scheduler_type=args.scheduler,
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
        )

        print(f"Starting training with config: {config}")
        train_model(config)

    elif args.command == "predict":
        checkpoint_path = _checkpoint_in_models(args.checkpoint)

        config = PredictionConfig(
            data_dir=args.data_dir,
            checkpoint_path=checkpoint_path,
            model_arch=args.model,
            num_classes=args.num_classes,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        print(f"Starting prediction with config: {config}")
        predict(config)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
