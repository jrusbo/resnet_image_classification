"""
This script handles the class imbalances that may appear because one class has too many images
compared to the other classes.
"""

import torch
from torchvision import datasets
from collections import Counter
from pathlib import Path


def check_and_get_weights(data_dir: Path, imbalance_threshold: float = 1.5):
    """
    Checks the imbalance ratio and returns the class weights if the imbalance ratio
    exceeds the imbalance threshold.
    Args:
        data_dir: Path to the dataset directory.
        imbalance_threshold: The imbalance ratio threshold.

    Returns:
        A PyTorch FloatTensor of class weights if imbalance is detected, otherwise None.
    """
    print("Scanning dataset to calculate class distribution...")

    # Look into the train images folder to get the class distribution.
    # Assume the standard ImageFolder structure where each class is a subfolder.
    train_dir = data_dir / "train"

    if not train_dir.exists():
        print(f"Error: Training directory '{train_dir}' not found. Cannot calculate class weights.")
        return None

    dataset = datasets.ImageFolder(train_dir)

    class_counts = Counter(dataset.targets)

    counts = [class_counts[i] for i in range(len(dataset.classes))]

    min_class_count = min(counts)
    max_class_count = max(counts)
    imbalance_ratio = max_class_count / min_class_count

    print(f"Total Training Images: {len(dataset)}")
    print(f"Number of Classes: {len(dataset.classes)}")
    print(f"Fewest images in a class: {min_class_count}")
    print(f"Most images in a class: {max_class_count}")
    print(f"Imbalance Ratio (Max/Min): {imbalance_ratio:.2f}x")

    if imbalance_ratio > imbalance_threshold:
        print("High imbalance detected")

        total_samples = len(dataset)
        num_classes = len(dataset.classes)

        print("Calculating class weights...")
        weights = []
        for count in counts:
            # Avoid division by 0
            safe_count = max(count, 1)
            weight = total_samples / (num_classes * safe_count)
            weights.append(weight)

        # Turn into a PyTorch FloatTensor, used for input to loss functions
        tensor_weights = torch.FloatTensor(weights)
        return tensor_weights

    else:
        print("\nDataset is relatively balanced. No class weights will be calculated.")
        return None


if __name__ == "__main__":
    DATA_DIR = "../datasets"
    final_weights = check_and_get_weights(Path(DATA_DIR))
    if final_weights is not None:
        print(f"\nFinal Class Weights:\n {final_weights}")
