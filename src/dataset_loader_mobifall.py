import os
import numpy as np
from src.feature_extraction import extract_features

WINDOW_SIZE = 128
STEP = 64


def sliding_window(data):
    windows = []
    for i in range(0, len(data) - WINDOW_SIZE, STEP):
        windows.append(data[i:i + WINDOW_SIZE])
    return windows


def load_sensor_file(path):
    """
    Robust loader for MobiFall files.
    Handles:
    - @DATA ARFF markers
    - headers
    - commas or spaces
    - bad lines
    """

    data = []
    start_reading = False

    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            # ARFF-style marker
            if line.upper().startswith("@DATA"):
                start_reading = True
                continue

            # Skip metadata lines
            if line.startswith("@") or line.startswith("#"):
                continue

            # If ARFF exists, only read after @DATA
            if start_reading is False and "@DATA" in open(path).read():
                continue

            parts = line.replace(",", " ").split()

            try:
                nums = [float(x) for x in parts]
                if len(nums) >= 3:
                    data.append(nums)
            except ValueError:
                continue

    return np.array(data)


def load_mobifall(base_path):
    """
    base_path -> data/mobifall
    """

    X, y = [], []

    for subject in os.listdir(base_path):
        if not subject.startswith("sub"):
            continue

        subj_path = os.path.join(base_path, subject)

        # ========== FALLS ==========
        falls_path = os.path.join(subj_path, "FALLS")
        if os.path.exists(falls_path):
            for fall_type in os.listdir(falls_path):
                fall_dir = os.path.join(falls_path, fall_type)
                
                if not os.path.isdir(fall_dir):
                    continue

                for file in os.listdir(fall_dir):
                    if "_acc_" not in file:
                        continue

                    acc_path = os.path.join(fall_dir, file)
                    gyro_path = acc_path.replace("_acc_", "_gyro_")

                    if not os.path.exists(gyro_path):
                        continue

                    acc = load_sensor_file(acc_path)
                    gyro = load_sensor_file(gyro_path)

                    if acc.shape[0] < WINDOW_SIZE or gyro.shape[0] < WINDOW_SIZE:
                        continue

                    acc = acc[:, -3:]
                    gyro = gyro[:, -3:]

                    min_len = min(acc.shape[0], gyro.shape[0])
                    acc = acc[:min_len]
                    gyro = gyro[:min_len]
                    data = np.hstack((acc, gyro))

                    for w in sliding_window(data):
                        feats = extract_features(w)
                        feats = np.append(feats, 1)  # dataset_id = 1
                        X.append(feats)
                        y.append(1)  # FALL

        # ========== ADL ==========
        adl_path = os.path.join(subj_path, "ADL")
        if os.path.exists(adl_path):
            for act in os.listdir(adl_path):
                act_dir = os.path.join(adl_path, act)
            
                if not os.path.isdir(act_dir):
                    continue

                for file in os.listdir(act_dir):
                    if "_acc_" not in file:
                        continue

                    acc_path = os.path.join(act_dir, file)
                    gyro_path = acc_path.replace("_acc_", "_gyro_")

                    if not os.path.exists(gyro_path):
                        continue

                    acc = load_sensor_file(acc_path)
                    gyro = load_sensor_file(gyro_path)

                    if acc.shape[0] < WINDOW_SIZE or gyro.shape[0] < WINDOW_SIZE:
                        continue

                    acc = acc[:, -3:]
                    gyro = gyro[:, -3:]
                    min_len = min(acc.shape[0], gyro.shape[0])
                    acc = acc[:min_len]
                    gyro = gyro[:min_len]
                    data = np.hstack((acc, gyro))

                    for w in sliding_window(data):
                        feats = extract_features(w)
                        feats = np.append(feats, 1)  # dataset_id = 1
                        X.append(feats)
                        y.append(0)  # ADL

    return np.array(X), np.array(y)
