import numpy as np
import os

def load_uci_har(base_path, split="train"):
    """
    base_path -> data/har/dataset
    split     -> train or test
    """

    split_path = os.path.join(base_path, split)

    if not os.path.exists(split_path):
        raise FileNotFoundError(f"{split_path} does not exist")

    x_file, y_file = None, None

    for f in os.listdir(split_path):
        if f.lower().startswith("x_") and f.lower().endswith(".txt"):
            x_file = f
        if f.lower().startswith("y_") and f.lower().endswith(".txt"):
            y_file = f

    if x_file is None or y_file is None:
        raise FileNotFoundError(
            f"X/y files not found in {split_path}. Found: {os.listdir(split_path)}"
        )

    X = np.loadtxt(os.path.join(split_path, x_file))
    y = np.loadtxt(os.path.join(split_path, y_file)).astype(int) - 1

    # dataset_id = 0 for HAR
    dataset_id = np.zeros((X.shape[0], 1))
    X = np.hstack((X, dataset_id))

    return X, y
