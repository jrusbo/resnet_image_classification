import time
import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from dataset import get_dataloaders, get_gpu_transforms
from model import get_model
from class_imbalance import check_and_get_weights

from config import LRSchedulerType, OptimizerType, TrainingConfig


def _build_run_dir(save_root: Path) -> Path:
    """
    Creates a unique directory for the current training run based on the timestamp.

    Args:
        save_root (Path): The root directory where runs are stored.

    Returns:
        Path: The absolute path to the newly created run directory.
    """
    run_name = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = save_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _compute_confusion_matrix(
    targets: list[int], preds: list[int], num_classes: int
) -> torch.Tensor:
    """
    Computes a confusion matrix from the predicted and target labels.

    Args:
        targets (list[int]): Ground truth labels.
        preds (list[int]): Predicted labels.
        num_classes (int): Number of distinct label classes.

    Returns:
        torch.Tensor: The computed confusion matrix of shape (num_classes, num_classes).
    """
    if not targets:
        return torch.zeros((num_classes, num_classes), dtype=torch.int64)

    t = torch.tensor(targets, dtype=torch.int64)
    p = torch.tensor(preds, dtype=torch.int64)
    bins = t * num_classes + p
    cm = torch.bincount(bins, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes)


def _save_csv(file_path: Path, headers: list[str], rows: list[list[object]]) -> None:
    """
    Saves a tabular data structure to a CSV file.

    Args:
        file_path (Path): Destination file path to save the CSV.
        headers (list[str]): The column headers.
        rows (list[list[object]]): The data rows to write into the CSV.
    """
    with file_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(headers)
        writer.writerows(rows)


def _save_history_csv(history: list[dict[str, float]], file_path: Path) -> None:
    """
    Saves the training history containing metrics from all epochs to CSV.

    Args:
        history (list[dict[str, float]]): The training metric records per epoch.
        file_path (Path): Destination CSV file path.
    """
    headers = [
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
    ]
    rows = [[row[h] for h in headers] for row in history]
    _save_csv(file_path, headers, rows)


def _collect_validation_predictions(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    gpu_val_transforms: nn.Module,
) -> tuple[list[int], list[int]]:
    """
    Collects raw target and prediction label integers over the validation set.

    Args:
        model (nn.Module): The classification model.
        val_loader (DataLoader): The dataset loader for the validating segment.
        device (torch.device): The computation device.
        gpu_val_transforms (nn.Module): Preprocessing transforms done directly on the GPU.

    Returns:
        tuple[list[int], list[int]]: A tuple containing true targets and predicted labels.
    """
    model.eval()
    targets: list[int] = []
    preds: list[int] = []

    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Evaluating Best Model", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = gpu_val_transforms(inputs)
            with autocast("cuda"):
                outputs = model(inputs)
            _, predicted = outputs.max(1)
            targets.extend(labels.detach().cpu().tolist())
            preds.extend(predicted.detach().cpu().tolist())

    return targets, preds


def _save_confusion_matrix_csv(
    cm: torch.Tensor, class_names: list[str], file_path: Path, digits: int = 0
) -> None:
    """
    Saves a confusion matrix to a CSV file.

    Args:
        cm (torch.Tensor): The confusion matrix tensor to save.
        class_names (list[str]): The corresponding human-readable column/row class identifiers.
        file_path (Path): Path to output the CSV file.
        digits (int): The precision for floating-point values when rounding. 0 means cast
            to integer.
    """
    headers = ["class"] + class_names
    if digits <= 0:
        rows = [[class_names[i]] + [int(v) for v in cm[i].tolist()] for i in range(cm.size(0))]
    else:
        rows = [
            [class_names[i]] + [round(float(v), digits) for v in cm[i].tolist()]
            for i in range(cm.size(0))
        ]
    _save_csv(file_path, headers, rows)


def _save_reports(
    output_dir: Path,
    run_name: str,
    best_epoch: int,
    history: list[dict[str, float]],
    best_targets: list[int],
    best_preds: list[int],
    class_names: list[str],
) -> None:
    """
    Coordinates and computes all necessary analytics artifacts into a structured 
    report saving routine.

    Args:
        output_dir (Path): Working directory to deploy report files.
        run_name (str): Label identity identifier of the active execution session.
        best_epoch (int): The best epoch identified based on the tracked validation objective score.
        history (list[dict[str, float]]): Trace logs of losses and accuracies across all epochs.
        best_targets (list[int): Collected empirical testing ground truths corresponding to 
            the maximum val performing epoch.
        best_preds (list[int]): Predicted output classes corresponding to `best_targets`.
        class_names (list[str]): String map dictionary connecting target tensor index sequences 
            to natural names.
    """
    if history:
        _save_history_csv(history, output_dir / "metrics_all_epochs.csv")

    if not best_targets:
        return

    cm = _compute_confusion_matrix(best_targets, best_preds, num_classes=len(class_names))
    cm_normalized = cm.float() / cm.sum(dim=1, keepdim=True).clamp_min(1.0)

    _save_confusion_matrix_csv(cm, class_names, output_dir / "confusion_matrix_raw.csv")
    _save_confusion_matrix_csv(
        cm_normalized, class_names, output_dir / "confusion_matrix_normalized.csv", digits=6
    )


def train_model(config: TrainingConfig) -> None:
    """
    Initiates and fully manages the core neural network training loop.

    Args:
        config (TrainingConfig): Data structures and parameters regulating the pipeline 
            execution environment.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA, but no GPU was detected.")

    device = torch.device("cuda")

    run_dir = _build_run_dir(config.save_root_dir)
    run_name = run_dir.name
    best_checkpoint_path: Path | None = None
    print(f"Save folder: {run_dir}")
    print("Model checkpoint file pattern: best_model_epoch_XXX.pth")
    print(f"Model: {config.model_arch.value}")

    train_loader, val_loader, _, class_names = get_dataloaders(
        config.data_dir,
        batch_size=config.batch_size,
        include_test=False,
        num_workers=config.num_workers,
    )

    if train_loader is None or val_loader is None:
        raise ValueError(
            "Either train_loader or val_loader resolved to None. "
            "Verify dataset availability within `config.data_dir`."
        )

    if class_names is None:
        class_names = [str(i) for i in range(config.num_classes)]
    elif len(class_names) != config.num_classes:
        print(
            f"WARNING: class_names length ({len(class_names)}) != "
            f"num_classes ({config.num_classes}). "
            "Using numeric class labels."
        )
        class_names = [str(i) for i in range(config.num_classes)]

    gpu_train_transforms, gpu_val_transforms = get_gpu_transforms(
        mixup_alpha=config.mixup_alpha,
        cutmix_alpha=config.cutmix_alpha,
        num_classes=config.num_classes,
    )

    model = get_model(device, config)

    # --- RESUME TRAINING ---
    start_epoch = 0
    if config.resume_checkpoint is not None and config.resume_checkpoint.exists():
        print(f"Loading checkpoint from: {config.resume_checkpoint}")
        checkpoint = torch.load(config.resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint)
        print("Checkpoint loaded successfully!")
    elif config.resume_checkpoint:
        print(
            f"WARNING: Checkpoint '{config.resume_checkpoint}' not found. "
            "Starting training from scratch."
        )
    else:
        print("No checkpoint, starting training from scratch.")

    class_weights = check_and_get_weights(config.data_dir)

    if class_weights is not None:
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=config.label_smoothing
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    if config.optimizer_type == OptimizerType.SGD:
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            weight_decay=config.weight_decay,
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )

    scaler = GradScaler("cuda")

    if config.lr_scheduler_type == LRSchedulerType.COSINE:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=2
        )

    best_val_acc = -1.0
    best_epoch = 0
    history: list[dict[str, float]] = []
    total_start_time = time.time()

    for epoch in range(start_epoch, config.epochs):
        epoch_start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch + 1}/{config.epochs} [LR: {current_lr:.6f}]")
        print("-" * 30)

        # TRAIN
        model.train()
        train_loss: float = 0.0
        train_correct: float = 0.0
        train_total: float = 0.0

        for inputs, labels in tqdm(train_loader, desc="Training", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            if config.mixup_alpha > 0 or config.cutmix_alpha > 0:
                inputs, labels = gpu_train_transforms(inputs, labels)
            else:
                inputs = gpu_train_transforms(inputs)

            optimizer.zero_grad()

            with autocast("cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * inputs.size(0)

            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            if labels.dim() > 1:
                # Soft-label top-1 accuracy: expected correctness under mixed targets.
                train_correct += labels.gather(1, predicted.unsqueeze(1)).sum().item()
            else:
                train_correct += predicted.eq(labels).sum().item()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = 100.0 * train_correct / train_total

        # VALIDATE
        model.eval()
        val_loss: float = 0.0
        val_correct: float = 0.0
        val_total: float = 0.0

        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validating", leave=False):
                inputs, labels = inputs.to(device), labels.to(device)

                inputs = gpu_val_transforms(inputs)

                with autocast("cuda"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = 100.0 * val_correct / val_total

        # Step scheduler
        if config.lr_scheduler_type == LRSchedulerType.PLATEAU:
            scheduler.step(epoch_val_loss)
        else:
            scheduler.step()

        epoch_duration = time.time() - epoch_start_time
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}%")
        print(f"Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.2f}%")
        print(f"Epoch Time: {epoch_duration:.2f}s")

        history.append(
            {
                "epoch": epoch + 1,
                "lr": float(current_lr),
                "train_loss": float(epoch_train_loss),
                "train_acc": float(epoch_train_acc),
                "val_loss": float(epoch_val_loss),
                "val_acc": float(epoch_val_acc),
            }
        )

        if epoch_val_acc > best_val_acc:
            print(
                f"Validation Accuracy Improved ({best_val_acc:.2f}% -> "
                f"{epoch_val_acc:.2f}%)! Saving model..."
            )
            best_val_acc = epoch_val_acc
            best_epoch = epoch + 1

            if best_checkpoint_path is not None and best_checkpoint_path.exists():
                best_checkpoint_path.unlink()

            best_checkpoint_path = run_dir / f"best_model_epoch_{best_epoch:03d}.pth"
            torch.save(model.state_dict(), str(best_checkpoint_path))

    total_time = time.time() - total_start_time
    if best_checkpoint_path is None and history:
        best_epoch = int(history[-1]["epoch"])
        best_checkpoint_path = run_dir / f"best_model_epoch_{best_epoch:03d}.pth"
        torch.save(model.state_dict(), str(best_checkpoint_path))

    best_targets: list[int] = []
    best_preds: list[int] = []
    if best_checkpoint_path is not None and best_checkpoint_path.exists():
        model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
        best_targets, best_preds = _collect_validation_predictions(
            model=model,
            val_loader=val_loader,
            device=device,
            gpu_val_transforms=gpu_val_transforms,
        )

    _save_reports(
        output_dir=run_dir,
        run_name=run_name,
        best_epoch=best_epoch,
        history=history,
        best_targets=best_targets,
        best_preds=best_preds,
        class_names=class_names,
    )

    print(f"\nTotal Training Time: {total_time:.2f}s")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Best Epoch: {best_epoch}")
    if best_checkpoint_path is not None:
        print(f"Saved best checkpoint: {best_checkpoint_path}")
    print(f"Saved metrics (CSV) in: {run_dir}")
