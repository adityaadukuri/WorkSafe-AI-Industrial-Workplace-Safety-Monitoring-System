import os
import numpy as np

def load_har_features(base_path, split="train"):
    """
    Loads precomputed UCI HAR features.

    Args:
        base_path: path to 'har/dataset'
        split: 'train' or 'test'

    Returns:
        X: (N, 561) feature matrix
        y: (N,) labels in range [0–5]
    """

    split_path = os.path.join(base_path, split)

    X_path = os.path.join(split_path, f"X_{split}.txt")
    y_path = os.path.join(split_path, f"y_{split}.txt")

    if not os.path.exists(X_path):
        raise FileNotFoundError(f"Missing file: {X_path}")

    X = np.loadtxt(X_path)
    y = np.loadtxt(y_path).astype(int) - 1  # convert 1–6 → 0–5

    return X, y
