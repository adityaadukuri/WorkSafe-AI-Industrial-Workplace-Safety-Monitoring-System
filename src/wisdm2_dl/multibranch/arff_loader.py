import numpy as np
import arff
import os


WINDOW_SIZE = 128
STRIDE = 64


def load_arff_file(path, sensor_type):
    """
    sensor_type: 'accel' or 'gyro'
    Returns:
      X : (N, 3) sensor values
      y : (N,) labels
    """
    with open(path, "r") as f:
        dataset = arff.load(f)

    data = dataset["data"]
    attributes = dataset["attributes"]

    # Explicitly select sensor axes by name
    if sensor_type == "accel":
        sensor_names = ["x", "y", "z"]
    elif sensor_type == "gyro":
        sensor_names = ["x", "y", "z"]
    else:
        raise ValueError("sensor_type must be 'accel' or 'gyro'")

    sensor_indices = []
    label_index = None

    for i, (name, attr_type) in enumerate(attributes):
        lname = name.lower()
        if any(axis in lname for axis in sensor_names) and attr_type in ["NUMERIC", "REAL"]:
            sensor_indices.append(i)
        elif lname in ["activity", "class", "label"]:
            label_index = i

    if len(sensor_indices) != 3:
        raise ValueError(
            f"{path}: expected 3 sensor columns, found {len(sensor_indices)}"
        )

    if label_index is None:
        raise ValueError(f"{path}: no label column found")

    X = []
    y = []

    for row in data:
        X.append([float(row[i]) for i in sensor_indices])
        y.append(row[label_index])

    return np.array(X), np.array(y)



def window_signal(X, y):
    X_windows = []
    y_windows = []

    for start in range(0, len(X) - WINDOW_SIZE + 1, STRIDE):
        end = start + WINDOW_SIZE
        X_windows.append(X[start:end])
        y_windows.append(y[start:end])

    return np.array(X_windows), np.array(y_windows)


def majority_vote(labels):
    return max(set(labels), key=list(labels).count)


def load_wisdm2_folder(folder_path):
    accel_dir = os.path.join(folder_path, "accel")
    gyro_dir = os.path.join(folder_path, "gyro")

    accel_files = sorted(f for f in os.listdir(accel_dir) if f.endswith(".arff"))
    gyro_files = sorted(f for f in os.listdir(gyro_dir) if f.endswith(".arff"))

    motion_windows = []
    posture_windows = []
    labels = []

    for af, gf in zip(accel_files, gyro_files):
        accel_raw, accel_labels = load_arff_file(
            os.path.join(accel_dir, af),
            sensor_type="accel"
        )

        gyro_raw, _ = load_arff_file(
            os.path.join(gyro_dir, gf),
            sensor_type="gyro"
        )
        # Window independently
        accel_w, accel_l = window_signal(accel_raw, accel_labels)
        gyro_w, _ = window_signal(gyro_raw, accel_labels[:len(gyro_raw)])

        # Align by window count
        n = min(len(accel_w), len(gyro_w))

        accel_w = accel_w[:n]
        gyro_w = gyro_w[:n]
        accel_l = accel_l[:n]

        # Motion = accel + gyro
        motion = np.concatenate([accel_w, gyro_w], axis=-1)

        # Posture = gravity proxy (low-freq accel)
        gravity = accel_w - accel_w.mean(axis=1, keepdims=True)

        motion_windows.append(motion)
        posture_windows.append(gravity)
        labels.extend([majority_vote(l) for l in accel_l])

    return (
        np.concatenate(motion_windows, axis=0),
        np.concatenate(posture_windows, axis=0),
        np.array(labels),
    )
