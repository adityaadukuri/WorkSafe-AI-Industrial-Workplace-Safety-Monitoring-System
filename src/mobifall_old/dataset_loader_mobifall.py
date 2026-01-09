import os
import numpy as np
from src.mobifall_old.feature_extraction import extract_features

WINDOW = 128
STEP = 64


def sliding_window(data):
    windows = []
    for i in range(0, len(data) - WINDOW, STEP):
        windows.append(data[i:i + WINDOW])
    return windows


def load_numeric_txt(path):
    """
    Robust loader:
    - skips @DATA, headers
    - handles commas/spaces
    """
    data = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("@") or line.startswith("#"):
                continue
            try:
                values = [float(v) for v in line.replace(",", " ").split()]
                data.append(values)
            except ValueError:
                continue
    return np.array(data)


def load_mobifall(base_path):
    X, y = [], []
    total_files = 0

    for subject in os.listdir(base_path):
        subj_path = os.path.join(base_path, subject)
        if not os.path.isdir(subj_path):
            continue

        # FALLS = 1, ADL = 0
        for label_name, label in [("FALLS", 1), ("ADL", 0)]:
            label_path = os.path.join(subj_path, label_name)
            if not os.path.exists(label_path):
                continue

            for root, _, files in os.walk(label_path):
                for file in files:
                    if not file.lower().endswith(".txt"):
                        continue
                    if "acc" not in file.lower():
                        continue

                    file_path = os.path.join(root, file)
                    acc = load_numeric_txt(file_path)

                    # Expect at least 3 columns (x,y,z)
                    if acc.ndim != 2 or acc.shape[1] < 3:
                        continue

                    acc = acc[:, :3]  # use only acc xyz
                    total_files += 1

                    windows = sliding_window(acc)
                    for w in windows:
                        feats = extract_features(
                            np.hstack((w, np.zeros_like(w)))  # fake gyro
                        )
                        X.append(feats)
                        y.append(label)

    print(f"Loaded {len(X)} windows from {total_files} acc files")
    return np.array(X), np.array(y)
