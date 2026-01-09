import os
import tensorflow as tf
from src.har_old.dataset_loader_har_inertial import load_har_inertial
from src.har_dl.cnn.cnn_model import build_cnn_model

BASE_PATH = "data/har/dataset"

X_train, y_train = load_har_inertial(BASE_PATH, split="train")
X_test, y_test = load_har_inertial(BASE_PATH, split="test")

model = build_cnn_model()

model.summary()

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=64
)

os.makedirs("models", exist_ok=True)
model.save("models/har_cnn_model.h5")

print("✅ CNN HAR model saved")
