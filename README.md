# NYCU Computer Vision 2026 HW1

* **Student ID:** 314553801
* **Name:** Joaquin Rus Bono

## Introduction
This repository contains the codebase for the Homework 1 Image Classification task. The objective is to classify an image dataset into 100 distinct categories using a model capacity of fewer than 100 million parameters. 

The final solution uses a ResNet50 backbone and an advanced, GPU-accelerated on-the-fly data augmentation pipeline (AutoAugment, random cropping, horizontal flipping) to mitigate severe overfitting. The model is trained using SGD with a `ReduceLROnPlateau` scheduler. During testing, it employs a 10-crop Test-Time Augmentation (TTA) strategy to guarantee highly robust predictions.

## Environment Setup
How to install dependencies.

**Note:** This project requires an **NVIDIA CUDA GPU** for training and inference. CPU-only and other accelerators are not supported.

Using `pip`:
```powershell
pip install -r requirements.txt
```

*(Alternatively, using `uv`):*
```powershell
uv sync
```

## Usage

### Training
How to train your model.

```powershell
uv run python src/main.py train --model resnet50 --optimizer sgd --lr 0.01 --epochs 25 --save-name run_res50_sgd_strongaug
```

**Training CLI Configuration Arguments:**
* `--data-dir` (Path): Path to dataset directory (default: `datasets`).
* `--epochs` (int): Number of epochs to train (default: `50`).
* `--batch-size` (int): Training batch size (default: `64`).
* `--lr` (float): Learning rate (default: `0.001`).
* `--resume` (Path): Path to a checkpoint to resume training from (optional).
* `--save-name` (str): Name of the folder inside `models/` where checkpoints will be saved.
* `--model` (str): ResNet architecture, e.g., `resnet18`, `resnet50`, etc. (default: `resnet50`).
* `--num-classes` (int): Number of target classes (default: `100`).
* `--weights-dir` (Path): Directory for downloading/storing pretrained weights.
* `--num-workers` (int): Number of data loading workers (default: `4`).
* `--optimizer` (str): Optimizer choice. Options: `adamw`, `sgd` (default: `adamw`).
* `--scheduler` (str): LR Scheduler choice. Options: `plateau`, `cosine` (default: `plateau`).
* `--mixup` (float): MixUp magnitude/alpha. `0.0` disables it (default: `0.0`).
* `--cutmix` (float): CutMix magnitude/alpha. `0.0` disables it (default: `0.0`).

### Inference
How to run inference.

```powershell
uv run python src/main.py predict --model resnet50 --checkpoint models/run_res50_sgd_strongaug/best_model_epoch_018.pth
```

**Inference CLI Configuration Arguments:**
* `--data-dir` (Path): Path to dataset directory containing the test set.
* `--checkpoint` (Path): Path or bare name of the checkpoint file containing the weights.
* `--batch-size` (int): Inference batch size (default: `64`).
* `--model` (str): Model architecture used in the checkpoint (default: `resnet50`).
* `--num-classes` (int): Number of classes (default: `100`).
* `--num-workers` (int): Number of data loading workers (default: `4`).

### Plotting Metrics
How to generate plots for your training runs. 
This script reads the CSV logs in your run directory and outputs graphs for the training loss, accuracy, and confusion matrix.

```powershell
uv run python src/plot_metrics.py models/run_res50_sgd_strongaug
```
*(If using standard pip, use `python src/plot_metrics.py models/run_res50_sgd_strongaug`)*

**Plotting CLI Configuration Arguments:**
* `run_dir` (positional): Path to the run directory containing the log CSVs.

## Performance Snapshot
![Leaderboard Screenshot](docs/img.png)
![Metrics Plot](docs/metrics_curve.png)
![Confusion Matrix](docs/confusion_matrix_raw.png)


---

## Formatting and linting

```powershell
uv sync --dev
uv run ruff format .
uv run ruff check .
```
