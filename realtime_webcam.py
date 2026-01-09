import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque, defaultdict
import time
import os
import sys

from src.pose.pose_unsafe_logic import detect_unsafe_bending_pose

last_global_alert_time = 0.0
GLOBAL_ALERT_INTERVAL = 2.0  # seconds


# COCO skeleton connections (YOLOv8 pose)
SKELETON_EDGES = [
    (5, 7), (7, 9),      # left arm
    (6, 8), (8, 10),     # right arm
    (5, 6),              # shoulders
    (5, 11), (6, 12),    # torso
    (11, 12),            # hips 
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16)   # right leg
]

def draw_skeleton(frame, pose, color):
    """
    Draws pose skeleton on frame.
    pose: (17, 2)
    """

    # Draw joints
    for x, y in pose:
        cv2.circle(frame, (int(x), int(y)), 4, color, -1)

    # Draw bones
    for i, j in SKELETON_EDGES:
        x1, y1 = pose[i]
        x2, y2 = pose[j]
        cv2.line(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color,
            2
        )


# -------------------------
# LOAD POSE MODEL
# -------------------------
pose_model = YOLO("yolov8n-pose.pt")

# Pose buffers per person ID
pose_buffers = defaultdict(lambda: deque(maxlen=30))

# Audio alert cooldown per person (seconds)
alert_cooldown = defaultdict(float)
ALERT_INTERVAL = 3  # seconds


# -------------------------
# CROSS-PLATFORM BEEP
# -------------------------
def play_alert():
    try:
        if sys.platform == "darwin":          # macOS
            os.system("say 'Unsafe posture detected'")
        elif sys.platform == "win32":          # Windows
            import winsound
            winsound.Beep(1000, 500)
        else:                                  # Linux
            print("\a")
    except Exception:
        pass


def main():
    global last_global_alert_time
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam")
        return

    print("✅ WorkSafe AI started with audio alerts. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = pose_model.track(
            frame,
            persist=True,
            verbose=False
        )[0]

        current_time = time.time()

        if results.keypoints is not None and results.boxes is not None:

            keypoints = results.keypoints.xy.cpu().numpy()
            boxes = results.boxes.xyxy.cpu().numpy()

            track_ids = (
                results.boxes.id.cpu().numpy()
                if results.boxes.id is not None
                else np.arange(len(keypoints))
            )

            for i, person_id in enumerate(track_ids):

                pose = keypoints[i]
                box = boxes[i]

                # -------------------------
                # UPDATE POSE BUFFER
                # -------------------------
                pose_buffers[person_id].append(pose)

                unsafe = 0
                if len(pose_buffers[person_id]) == pose_buffers[person_id].maxlen:
                    unsafe = detect_unsafe_bending_pose(
                        np.array(pose_buffers[person_id])
                    )

                # -------------------------
                # AUDIO ALERT (WITH COOLDOWN)
                # -------------------------
                if unsafe:
                    if(
                    current_time - alert_cooldown[person_id] > ALERT_INTERVAL and
        current_time - last_global_alert_time > GLOBAL_ALERT_INTERVAL
                    ):
                        play_alert()
                        alert_cooldown[person_id] = current_time
                        last_global_alert_time = current_time

                # -------------------------
                # DRAW BOX + LABEL
                # -------------------------
                x1, y1, x2, y2 = map(int, box)
                color = (0, 0, 255) if unsafe else (0, 255, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label = f"ID {int(person_id)} - {'UNSAFE' if unsafe else 'SAFE'}"
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )
                # ------- draw skeleton ---------
                draw_skeleton(frame, pose, color)

        cv2.imshow("WorkSafe AI – Multi-Person Safety Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    
    main()
