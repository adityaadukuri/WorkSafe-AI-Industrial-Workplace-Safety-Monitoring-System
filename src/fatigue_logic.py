import numpy as np

def compute_fatigue_index(feature_history):
    if len(feature_history) < 10:
        return 0.0
    return float(np.mean(np.var(feature_history, axis=0)))
