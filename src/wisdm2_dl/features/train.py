import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from src.wisdm2_dl.features.arff_feature_loader import (
    load_wisdm2_feature_dataset
)
from src.wisdm2_dl.features.model import build_feature_expert


# ================= PATHS =================
DATA_PATH = "data/wisdm2/wisdm-dataset/arff_files"
MODEL_OUT = "models/wisdm2_feature_expert.h5"


# ================= LOAD DATA =================
print("Loading WISDM2 feature dataset...")
X, labels = load_wisdm2_feature_dataset(DATA_PATH)

print("Feature matrix shape:", X.shape)
print("Raw labels shape:", labels.shape)


# ================= LABEL ENCODING =================
unique_labels = sorted(set(labels))
label_map = {lab: i for i, lab in enumerate(unique_labels)}

y_encoded = np.array([label_map[l] for l in labels])
y_onehot = to_categorical(y_encoded)

num_classes = y_onehot.shape[1]
input_dim = X.shape[1]

print("Number of classes:", num_classes)
print("Input feature dim:", input_dim)


# ================= MODEL =================
model = build_feature_expert(input_dim, num_classes)

model.compile(
    optimizer=Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ================= TRAIN =================
model.fit(
    X,
    y_onehot,
    epochs=50,
    batch_size=128,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=8, restore_best_weights=True)]
)

model.save(MODEL_OUT)
print("✅ WISDM2 Feature Expert saved:", MODEL_OUT)
