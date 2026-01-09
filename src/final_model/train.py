import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from src.final_model.dataset import load_fusion_dataset
from src.final_model.model import build_fusion_model


# ================= LOAD DATA =================
print("Loading fusion dataset...")
X, y, expert_id = load_fusion_dataset()

# Encode labels globally
unique_labels = sorted(set(y))
label_map = {lab: i for i, lab in enumerate(unique_labels)}
y_encoded = np.array([label_map[l] for l in y])
y_onehot = to_categorical(y_encoded)

num_classes = y_onehot.shape[1]

print("Fusion dataset shape:", X.shape)
print("Number of classes:", num_classes)


# ================= MODEL =================
model = build_fusion_model(num_classes)

model.compile(
    optimizer=Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ================= TRAIN =================
model.fit(
    [X, expert_id],
    y_onehot,
    epochs=40,
    batch_size=256,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=6, restore_best_weights=True)]
)

model.save("models/final_model.h5")
print("✅ FINAL_MODEL saved: models/final_model.h5")
