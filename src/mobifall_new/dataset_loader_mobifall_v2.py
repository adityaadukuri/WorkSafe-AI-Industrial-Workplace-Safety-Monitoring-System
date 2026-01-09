import os
import numpy as np

# -------------------------------------------------
# Utility: sliding window
# -------------------------------------------------
def sliding_window(data, window_size=128, step=64):
    windows = []
    for i in range(0, len(data) - window_size, step):
        windows.append(data[i:i + window_size])
    return windows


# -------------------------------------------------
# Utility: robust numeric txt loader (handles @DATA)
# -------------------------------------------------
def load_numeric_txt(path):
    data = []
    start = False

    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.upper().startswith("@DATA"):
                start = True
                continue

            if line.startswith("@") or line.startswith("#"):
                continue

            if "," in line:
                parts = line.split(",")
            else:
                parts = line.split()

            try:
                values = [float(p) for p in parts]
                data.append(values)
            except ValueError:
                continue

    return np.array(data)


# -------------------------------------------------
# MAIN LOADER (SUBJECT-WISE SPLIT)
# -------------------------------------------------
from src.mobifall_new.feature_extraction import extract_features

def load_mobifall_subjectwise_v2(base_path):
    Xtr, ytr, Xte, yte = [], [], [], []

    for subject in os.listdir(base_path):
        subj_path = os.path.join(base_path, subject)
        if not os.path.isdir(subj_path):
            continue

        try:
            sid = int(subject.replace("sub", ""))
        except ValueError:
            continue

        is_train = sid <= 20

        for label_name, label in [("FALLS", 1), ("ADL", 0)]:
            p = os.path.join(subj_path, label_name)
            if not os.path.exists(p):
                continue

            for root, _, files in os.walk(p):
                for f in files:
                    if "acc" not in f.lower():
                        continue

                    file_path = os.path.join(root, f)
                    acc = load_numeric_txt(file_path)

                    if acc.ndim != 2 or acc.shape[1] < 3:
                        continue

                    acc = acc[:, :3]

                    for w in sliding_window(acc):
                        # pad gyro channels (not available)
                        window6 = np.hstack((w, np.zeros_like(w)))
                        feats = extract_features(window6)

                        if is_train:
                            Xtr.append(feats)
                            ytr.append(label)
                        else:
                            Xte.append(feats)
                            yte.append(label)

    return (
        np.array(Xtr),
        np.array(ytr),
        np.array(Xte),
        np.array(yte),
    )
