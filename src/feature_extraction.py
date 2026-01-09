import numpy as np
from scipy.stats import entropy


def extract_features(window):
    """
    window shape: (128, 6)
    acc(x,y,z) + gyro(x,y,z)
    """
    features = []

    # -------------------------
    # 1. AXIS-WISE FEATURES
    # -------------------------
    for axis in range(window.shape[1]):
        signal = window[:, axis]

        # Time-domain
        features.append(np.mean(signal))
        features.append(np.std(signal))
        features.append(np.min(signal))
        features.append(np.max(signal))
        features.append(np.sum(np.abs(signal)) / len(signal))  # SMA

        # Frequency-domain
        fft_vals = np.abs(np.fft.rfft(signal))
        features.append(np.sum(fft_vals ** 2))        # Energy
        features.append(entropy(fft_vals + 1e-6))     # Spectral entropy

    # -------------------------
    # 2. JERK FEATURES (ONLY ON ACC)
    # -------------------------
    # Use only accelerometer (first 3 columns)
    acc = window[:, :3]

    if acc.shape[0] > 1:
        jerk = np.diff(acc, axis=0)
        jerk_magnitude = np.linalg.norm(jerk, axis=1)

        features.append(np.mean(jerk_magnitude))
        features.append(np.max(jerk_magnitude))
    else:
        features.append(0.0)
        features.append(0.0)

    return np.array(features)
