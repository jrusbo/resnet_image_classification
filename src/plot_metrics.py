"""
This module provides functions to plot training and validation metrics,
as well as confusion matrices, from CSV files generated during model training.
"""

import argparse
from pathlib import Path
from typing import Any
import pandas as pd
import matplotlib.pyplot as plt


def plot_metrics(run_dir: Path) -> None:
    """
    Reads metric and confusion matrix CSV files from a given run directory
    and generates corresponding plot images (PNG format).

    Args:
        run_dir (Path): The directory containing the metrics CSV files.
                        Expected files include 'metrics_all_epochs.csv'
                        and 'confusion_matrix_{raw|normalized}.csv'.
    """
    metrics_file = run_dir / "metrics_all_epochs.csv"
    if metrics_file.exists():
        df = pd.read_csv(str(metrics_file))
        if not df.empty:
            epochs = df["epoch"]
            best_idx = df["val_acc"].idxmax()
            best_epoch = epochs[best_idx]
            best_val_acc = df.loc[best_idx, "val_acc"]

            fig, ax1 = plt.subplots(figsize=(10, 6))

            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Loss", color="tab:red")
            (l1,) = ax1.plot(
                epochs, df["train_loss"], color="tab:red", linestyle="-", label="Train Loss"
            )
            (l2,) = ax1.plot(
                epochs, df["val_loss"], color="tab:red", linestyle="--", label="Val Loss"
            )
            ax1.tick_params(axis="y", labelcolor="tab:red")

            ax2 = ax1.twinx()
            ax2.set_ylabel("Accuracy (%)", color="tab:blue")
            (l3,) = ax2.plot(
                epochs, df["train_acc"], color="tab:blue", linestyle="-", label="Train Acc"
            )
            (l4,) = ax2.plot(
                epochs, df["val_acc"], color="tab:blue", linestyle="--", label="Val Acc"
            )
            ax2.tick_params(axis="y", labelcolor="tab:blue")

            # Signal best epoch
            axvline = ax2.axvline(
                x=best_epoch, color="tab:green", linestyle=":", label=f"Best Epoch ({best_epoch})"
            )
            ax2.scatter([best_epoch], [best_val_acc], color="tab:green", s=100, zorder=5)

            lines: list[Any] = [l1, l2, l3, l4, axvline]
            labels_raw = [line.get_label() for line in lines]
            labels_str: list[str] = list(map(str, labels_raw))

            ax1.legend(lines, labels_str, loc="center right")

            plt.title("Training and Validation Metrics")
            fig.tight_layout()
            fig.savefig(run_dir / "metrics_curve.png", dpi=200)
            plt.close(fig)
            print(f"Saved metrics curve to {run_dir / 'metrics_curve.png'}")

    for cm_type in ["raw", "normalized"]:
        cm_file = run_dir / f"confusion_matrix_{cm_type}.csv"
        if cm_file.exists():
            df = pd.read_csv(str(cm_file))
            class_names = df["class"].astype(str).tolist()
            matrix = df.drop(columns=["class"]).values

            num_classes = matrix.shape[0]
            fig_size = max(12, min(30, int(num_classes * 0.24)))
            fig, ax = plt.subplots(figsize=(fig_size, fig_size))

            if cm_type == "normalized":
                image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
            else:
                image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")

            ax.set_title(f"Confusion Matrix ({cm_type}) - Best Epoch")
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")

            if num_classes <= 40:
                tick_positions = list(range(num_classes))
                ax.set_xticks(tick_positions)
                ax.set_yticks(tick_positions)
                ax.set_xticklabels(class_names, fontsize=7, rotation=90)
                ax.set_yticklabels(class_names, fontsize=7)
            else:
                ax.set_xticks([])
                ax.set_yticks([])

            cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Fraction" if cm_type == "normalized" else "Count")
            fig.tight_layout()
            fig.savefig(run_dir / f"confusion_matrix_{cm_type}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
            cm_path = run_dir / f"confusion_matrix_{cm_type}.png"
            print(f"Saved confusion matrix ({cm_type}) to {cm_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=str, help="Path to the run directory")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists() or not run_dir.is_dir():
        print(f"Error: Directory {run_dir} does not exist.")
    else:
        plot_metrics(run_dir)
