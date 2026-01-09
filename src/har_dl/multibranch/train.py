import inspect
import src.har_dl.multibranch.model as m
print("USING model.py FROM:", inspect.getfile(m))

import os
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from src.har_dl.multibranch.model import build_multibranch_model


# ===================== PATHS =====================
DATA_PATH = "data/har/dataset/train/Inertial Signals"
LABEL_PATH = "data/har/dataset/train/y_train.txt"
MODEL_OUT = "har_multibranch_cnn.h5"


# ===================== DATA LOADER =====================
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


# ===================== LOAD DATA =====================
motion, posture = load_inertial_data(DATA_PATH)

y = np.loadtxt(LABEL_PATH).astype(int) - 1
y = to_categorical(y)

timesteps = motion.shape[1]
num_classes = y.shape[1]


# ===================== MODEL =====================
model = build_multibranch_model(timesteps, num_classes)

model.compile(
    optimizer=Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ===================== TRAIN =====================
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5
    )
]

model.fit(
    [motion, posture],
    y,
    validation_split=0.2,
    epochs=100,
    batch_size=64,
    shuffle=True,
    callbacks=callbacks
)

print("\nLAYERS JUST BEFORE SAVING:")
for layer in model.layers:
    print(layer.name)

model.save("models/har_dl_multibranch_final_project_file/har_multibranch_cnn.h5")

#model.save(MODEL_OUT)
print(f"\n✅ Model saved as {MODEL_OUT}")
