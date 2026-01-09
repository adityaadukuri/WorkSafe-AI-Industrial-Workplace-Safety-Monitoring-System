import numpy as np
from scipy.stats import entropy

def extract_features(window):
    features = []

    for axis in range(window.shape[1]):
        s = window[:, axis]

        features += [
            np.mean(s),
            np.std(s),
            np.max(s),
            np.min(s),
            np.sum(np.abs(s)) / len(s),  # SMA
        ]

        fft = np.abs(np.fft.rfft(s))
        features.append(np.sum(fft ** 2))      # Energy
        features.append(entropy(fft + 1e-6))   # Entropy

    acc = window[:, :3]
    acc_mag = np.linalg.norm(acc, axis=1)

    features += [
        np.mean(acc_mag),
        np.std(acc_mag),
        np.max(acc_mag),
    ]

    jerk = np.diff(acc, axis=0)
    jerk_mag = np.linalg.norm(jerk, axis=1)

    features += [
        np.mean(jerk_mag),
        np.max(jerk_mag),
    ]

    return np.array(features)
