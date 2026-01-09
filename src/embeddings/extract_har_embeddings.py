# ============================================================
# File: src/embeddings/extract_har_embeddings.py
# Purpose: Extract 128-D embeddings from HAR multibranch expert
# ============================================================

import os
import numpy as np
from tensorflow.keras.models import load_model, Model


# ===================== PATHS (DO NOT GUESS) =====================
MODEL_PATH = "models/har_dl_multibranch_final_project_file/har_multibranch_cnn.h5"

DATA_PATH = "data/har/dataset/train/Inertial Signals"
LABEL_PATH = "data/har/dataset/train/y_train.txt"

OUTPUT_DIR = "embeddings_output"
EMB_FILE = os.path.join(OUTPUT_DIR, "har_embeddings.npy")
LABEL_FILE = os.path.join(OUTPUT_DIR, "har_labels.npy")


# ===================== SAFETY =====================
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===================== DATA LOADER =====================
def load_signal(path):
    return np.loadtxt(path)


def load_har_inertial_data(base_path):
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


# ===================== LOAD MODEL =====================
print("Loading trained HAR expert model...")
model = load_model(MODEL_PATH)

# IMPORTANT: extract embedding layer
embedding_model = Model(
    inputs=model.input,
    outputs=model.get_layer("embedding").output
)

print("Embedding model ready.")


# ===================== LOAD DATA =====================
print("Loading HAR inertial data...")
motion, posture = load_har_inertial_data(DATA_PATH)

labels = np.loadtxt(LABEL_PATH).astype(int) - 1


# ===================== EXTRACT EMBEDDINGS =====================
print("Extracting embeddings...")

embeddings = embedding_model.predict(
    [motion, posture],
    batch_size=64,
    verbose=1
)

print("Embeddings shape:", embeddings.shape)


# ===================== SAVE =====================
np.save(EMB_FILE, embeddings)
np.save(LABEL_FILE, labels)

print("\n✅ DONE")
print(f"Embeddings saved to: {EMB_FILE}")
print(f"Labels saved to:     {LABEL_FILE}")
