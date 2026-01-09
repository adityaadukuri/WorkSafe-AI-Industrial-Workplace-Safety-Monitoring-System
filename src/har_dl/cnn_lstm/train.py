import os
import tensorflow as tf

from src.har_old.dataset_loader_har_inertial import load_har_inertial
from src.har_dl.cnn_lstm.model import build_model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# -------------------------
# Load data
# -------------------------
Xtr, ytr = load_har_inertial("data/har/dataset", "train")
Xte, yte = load_har_inertial("data/har/dataset", "test")

# -------------------------
# Build model
# -------------------------
model = build_model()

# -------------------------
# Callbacks
# -------------------------
os.makedirs("models", exist_ok=True)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "models/har_cnn_lstm_best.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# -------------------------
# Train
# -------------------------
history = model.fit(
    Xtr,
    ytr,
    validation_data=(Xte, yte),
    epochs=30,          # callbacks decide stopping
    batch_size=64,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1
)

# -------------------------
# Save final model
# -------------------------
model.save("models/har_cnn_lstm_final.h5")
