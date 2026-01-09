import os
import tensorflow as tf

from src.har_old.dataset_loader_har_inertial import load_har_inertial_gravity
from src.har_dl.cnn_gravity.model import build_model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# -------------------------
# Load dataset
# -------------------------
Xtr, ytr = load_har_inertial_gravity("data/har/dataset", "train")
Xte, yte = load_har_inertial_gravity("data/har/dataset", "test")

# -------------------------
# Build model
# -------------------------
model = build_model()

# -------------------------
# Re-compile with lower learning rate (stability)
# -------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------
# Callbacks
# -------------------------

# 1. Early stopping (stop at best point)
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# 2. Reduce LR on plateau (Option B)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

# 3. Save best model only
os.makedirs("models", exist_ok=True)
checkpoint = ModelCheckpoint(
    filepath="models/har_cnn_gravity_best.h5",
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
    epochs=30,                 # higher cap, callbacks decide when to stop
    batch_size=64,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

# -------------------------
# Save final model (optional)
# -------------------------
model.save("models/har_cnn_gravity_final.h5")
