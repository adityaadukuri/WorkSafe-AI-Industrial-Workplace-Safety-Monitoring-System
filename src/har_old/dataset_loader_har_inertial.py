import os
import numpy as np

WINDOW_SIZE = 128

def load_har_inertial(base_path, split="train"):
    """
    Returns X: (N, 128, 6) -> body_acc (3) + body_gyro (3)
    """
    inertial_path = os.path.join(base_path, split, "Inertial Signals")

    body_acc = [
        np.loadtxt(os.path.join(inertial_path, f"body_acc_{axis}_{split}.txt"))
        for axis in ["x", "y", "z"]
    ]
    gyro = [
        np.loadtxt(os.path.join(inertial_path, f"body_gyro_{axis}_{split}.txt"))
        for axis in ["x", "y", "z"]
    ]

    body_acc = np.stack(body_acc, axis=2)   # (N, 128, 3)
    gyro = np.stack(gyro, axis=2)           # (N, 128, 3)

    X = np.concatenate([body_acc, gyro], axis=2)

    y = np.loadtxt(os.path.join(base_path, split, f"y_{split}.txt")).astype(int) - 1

    return X, y


def load_har_inertial_gravity(base_path, split="train"):
    """
    Returns X: (N, 128, 9)
    body_acc (3) + gravity (3) + body_gyro (3)
    """

    inertial_path = os.path.join(base_path, split, "Inertial Signals")

    # Body acceleration
    body_acc = [
        np.loadtxt(os.path.join(inertial_path, f"body_acc_{axis}_{split}.txt"))
        for axis in ["x", "y", "z"]
    ]

    # Total acceleration
    total_acc = [
        np.loadtxt(os.path.join(inertial_path, f"total_acc_{axis}_{split}.txt"))
        for axis in ["x", "y", "z"]
    ]

    # Gyroscope
    gyro = [
        np.loadtxt(os.path.join(inertial_path, f"body_gyro_{axis}_{split}.txt"))
        for axis in ["x", "y", "z"]
    ]

    body_acc = np.stack(body_acc, axis=2)     # (N, 128, 3)
    total_acc = np.stack(total_acc, axis=2)   # (N, 128, 3)
    gyro = np.stack(gyro, axis=2)             # (N, 128, 3)

    gravity = total_acc - body_acc

    X = np.concatenate([body_acc, gravity, gyro], axis=2)

    y = np.loadtxt(os.path.join(base_path, split, f"y_{split}.txt")).astype(int) - 1

    return X, y
