import numpy as np
import os


def load_mobifall_dataset(base_path):
    """
    Expected structure:
    data/mobifall/
      ├── X.npy   -> (N, T, 6)
      └── y.npy   -> (N,) 0 = no-fall, 1 = fall
    """
    X = np.load(os.path.join(base_path, "X.npy"))
    y = np.load(os.path.join(base_path, "y.npy"))

    return X, y
