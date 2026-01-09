import cv2
import numpy as np
from ultralytics import YOLO

pose_model = YOLO("yolov8n-pose.pt")

def extract_pose_sequence(video_path):
    cap = cv2.VideoCapture(video_path)
    poses = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = pose_model(frame, verbose=False)[0]
        if result.keypoints is not None:
            poses.append(result.keypoints.xy.cpu().numpy()[0])

    cap.release()
    return np.array(poses)
