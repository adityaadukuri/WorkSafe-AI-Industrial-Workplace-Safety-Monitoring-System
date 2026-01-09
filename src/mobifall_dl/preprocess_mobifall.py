import os
import numpy as np


BASE_PATH = "data/mobifall"
OUT_PATH = "data/mobifall"
WINDOW = 128


def load_sensor_file(path):
    data = []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                x, y, z = float(parts[-3]), float(parts[-2]), float(parts[-1])
                data.append([x, y, z])
            except:
                continue

    data = np.array(data)

    # Ensure correct shape
    if data.ndim != 2 or data.shape[1] != 3:
        return None

    return data



def window_signal(sig, window):
    windows = []
    for i in range(0, len(sig) - window, window):
        windows.append(sig[i:i+window])
    return windows


X, y = [], []

subjects = sorted([d for d in os.listdir(BASE_PATH) if d.startswith("sub")])

for sub in subjects:
    sub_path = os.path.join(BASE_PATH, sub)

    # -------- FALLS --------
    falls_path = os.path.join(sub_path, "FALLS")
    if os.path.exists(falls_path):
        for fall_type in os.listdir(falls_path):
            fpath = os.path.join(falls_path, fall_type)








            acc_files = [f for f in os.listdir(fpath) if "_acc_" in f]
            gyro_files = [f for f in os.listdir(fpath) if "_gyro_" in f]

            # Build lookup by trial id
            gyro_map = {}
            for g in gyro_files:
                key = g.replace("_gyro_", "_")
                gyro_map[key] = g

            for acc_f in acc_files:
                key = acc_f.replace("_acc_", "_")
                if key not in gyro_map:
                    continue  # no matching gyro

                gyro_f = gyro_map[key]

                acc = load_sensor_file(os.path.join(fpath, acc_f))
                gyro = load_sensor_file(os.path.join(fpath, gyro_f))

                if acc is None or gyro is None:
                    continue

                min_len = min(len(acc), len(gyro))
                if min_len < WINDOW:
                    continue

                acc = acc[:min_len]
                gyro = gyro[:min_len]

                signal = np.concatenate([acc, gyro], axis=1)

                for w in window_signal(signal, WINDOW):
                    X.append(w)
                    y.append(1)

    # -------- ADL / NON-FALL --------
    adl_path = os.path.join(sub_path, "ADL")
    if os.path.exists(adl_path):
        for act in os.listdir(adl_path):
            apath = os.path.join(adl_path, act)

            acc_files = [f for f in os.listdir(fpath) if "_acc_" in f]
            gyro_files = [f for f in os.listdir(fpath) if "_gyro_" in f]

            # Build lookup by trial id
            gyro_map = {}
            for g in gyro_files:
                key = g.replace("_gyro_", "_")
                gyro_map[key] = g

            for acc_f in acc_files:
                key = acc_f.replace("_acc_", "_")
                if key not in gyro_map:
                    continue  # no matching gyro

                gyro_f = gyro_map[key]

                acc = load_sensor_file(os.path.join(fpath, acc_f))
                gyro = load_sensor_file(os.path.join(fpath, gyro_f))

                if acc is None or gyro is None:
                    continue

                min_len = min(len(acc), len(gyro))
                if min_len < WINDOW:
                    continue

                acc = acc[:min_len]
                gyro = gyro[:min_len]

                signal = np.concatenate([acc, gyro], axis=1)

                for w in window_signal(signal, WINDOW):
                    X.append(w)
                    y.append(1)


X = np.array(X)
y = np.array(y)

print("Final X shape:", X.shape)
print("Final y shape:", y.shape)

np.save(os.path.join(OUT_PATH, "X.npy"), X)
np.save(os.path.join(OUT_PATH, "y.npy"), y)

print("✅ Saved X.npy and y.npy")
