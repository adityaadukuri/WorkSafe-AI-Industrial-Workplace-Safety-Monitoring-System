import numpy as np

def detect_unsafe_bending(acc_window, threshold_deg=45):
    acc_x = acc_window[:, 0]
    acc_z = acc_window[:, 2]

    tilt = np.abs(np.degrees(np.arctan2(acc_x, acc_z)))
    return 1 if tilt.mean() > threshold_deg else 0
