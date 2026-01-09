import numpy as np

def extract_pose_features(pose_window):
    features = []

    features.extend(np.mean(pose_window, axis=(0, 1)))

    velocity = np.diff(pose_window, axis=0)
    features.append(np.mean(np.linalg.norm(velocity, axis=2)))

    shoulder = pose_window[:, 5]
    hip = pose_window[:, 11]

    trunk_angle = np.mean(
        np.abs(np.arctan2(
            shoulder[:, 0] - hip[:, 0],
            shoulder[:, 1] - hip[:, 1]
        ))
    )

    features.append(trunk_angle)
    return np.array(features)
