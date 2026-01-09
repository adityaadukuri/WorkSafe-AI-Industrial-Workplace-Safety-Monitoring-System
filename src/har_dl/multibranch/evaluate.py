import os
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix


DATA_PATH = "data/har/dataset/train/Inertial Signals"
LABEL_PATH = "data/har/dataset/train/y_train.txt"
MODEL_PATH = "har_multibranch_cnn.h5"


def load_signal(path):
    return np.loadtxt(path)


def load_inertial_data(base_path):
    body_acc = np.stack([
        load_signal(os.path.join(base_path, "body_acc_x_train.txt")),
        load_signal(os.path.join(base_path, "body_acc_y_train.txt")),
        load_signal(os.path.join(base_path, "body_acc_z_train.txt")),
    ], axis=-1)

    body_gyro = np.stack([
        load_signal(os.path.join(base_path, "body_gyro_x_train.txt")),
        load_signal(os.path.join(base_path, "body_gyro_y_train.txt")),
        load_signal(os.path.join(base_path, "body_gyro_z_train.txt")),
    ], axis=-1)

    total_acc = np.stack([
        load_signal(os.path.join(base_path, "total_acc_x_train.txt")),
        load_signal(os.path.join(base_path, "total_acc_y_train.txt")),
        load_signal(os.path.join(base_path, "total_acc_z_train.txt")),
    ], axis=-1)

    gravity = total_acc - body_acc
    motion = np.concatenate([body_acc, body_gyro], axis=-1)

    return motion, gravity


# ===================== LOAD =====================
motion, posture = load_inertial_data(DATA_PATH)
y_true = np.loadtxt(LABEL_PATH).astype(int) - 1

model = load_model(MODEL_PATH)

y_pred = model.predict([motion, posture]).argmax(axis=1)

print("\n📊 Classification Report")
print(classification_report(y_true, y_pred))

print("\n🧩 Confusion Matrix")
print(confusion_matrix(y_true, y_pred))
