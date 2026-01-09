import numpy as np

def detect_unsafe_bending_pose(
    pose_window,
    drop_threshold_px=220,
    sustain_ratio=0.6
):
    """
    FINAL working unsafe bending detector
    tuned for FRONT webcam + YOLOv8 pose.

    pose_window: (T, 17, 2)
    """

    if len(pose_window) < 10:
        return 0

    shoulder_y = pose_window[:, 5, 1]  # left shoulder Y
    hip_y = pose_window[:, 11, 1]      # left hip Y

    vertical_drop = hip_y - shoulder_y

    # Count how many frames exceed threshold
    unsafe_frames = np.sum(vertical_drop > drop_threshold_px)

    # Unsafe only if sustained
    if unsafe_frames / len(vertical_drop) >= sustain_ratio:
        return 1

    return 0
