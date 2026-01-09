import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from src.wisdm2_dl.multibranch.model import build_multibranch_model
from src.wisdm2_dl.multibranch.arff_loader import load_wisdm2_folder


# ================= PATHS =================
PHONE_PATH = "data/wisdm2/wisdm-dataset/arff_files/phone"
WATCH_PATH = "data/wisdm2/wisdm-dataset/arff_files/watch"
MODEL_OUT = "models/wisdm2_multibranch_cnn.h5"


# ================= LOAD DATA =================
motion_phone, posture_phone, labels_phone = load_wisdm2_folder(PHONE_PATH)
motion_watch, posture_watch, labels_watch = load_wisdm2_folder(WATCH_PATH)

# Combine phone + watch (window-level aligned)
motion = np.concatenate([motion_phone, motion_watch], axis=0)
posture = np.concatenate([posture_phone, posture_watch], axis=0)
labels = np.concatenate([labels_phone, labels_watch], axis=0)

# Encode labels
unique_labels = sorted(set(labels))
label_map = {lab: i for i, lab in enumerate(unique_labels)}
labels_encoded = np.array([label_map[l] for l in labels])
labels_onehot = to_categorical(labels_encoded)


timesteps = motion.shape[1]
# ================= LABEL ENCODING =================
unique_labels = sorted(set(labels))
label_map = {lab: i for i, lab in enumerate(unique_labels)}

labels_encoded = np.array([label_map[l] for l in labels])
labels_onehot = to_categorical(labels_encoded)

num_classes = labels_onehot.shape[1]

print("Labels shape (raw):", labels.shape)
print("Labels shape (one-hot):", labels_onehot.shape)
print("Number of classes:", num_classes)

# ================= MODEL =================
model = build_multibranch_model(timesteps, num_classes)

model.compile(
    optimizer=Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ================= TRAIN =================
model.fit(
    [motion, posture],
    labels_onehot,
    epochs=50,
    batch_size=64,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=8, restore_best_weights=True)]
)

model.save(MODEL_OUT)
print("✅ WISDM2 expert saved:", MODEL_OUT)
