import numpy as np
from scipy.stats import entropy

def extract_features(window):
    features = []

    for axis in range(window.shape[1]):
        signal = window[:, axis]
        features += [
            np.mean(signal),
            np.std(signal),
            np.min(signal),
            np.max(signal),
            np.sum(np.abs(signal)) / len(signal),
        ]

        fft_vals = np.abs(np.fft.rfft(signal))
        features.append(np.sum(fft_vals ** 2))
        features.append(entropy(fft_vals + 1e-6))

    acc = window[:, :3]
    jerk = np.diff(acc, axis=0)
    jerk_mag = np.linalg.norm(jerk, axis=1)

    features.append(np.mean(jerk_mag))
    features.append(np.max(jerk_mag))

    return np.array(features)
