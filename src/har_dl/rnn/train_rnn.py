import os
import tensorflow as tf
from src.har_old.dataset_loader_har_inertial import load_har_inertial
from src.har_dl.rnn.rnn_model import build_rnn_model

BASE_PATH = "data/har/dataset"

X_train, y_train = load_har_inertial(BASE_PATH, split="train")
X_test, y_test = load_har_inertial(BASE_PATH, split="test")

model = build_rnn_model(cell="lstm")  # change to "gru" if needed

model.summary()

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=25,
    batch_size=64
)

os.makedirs("models", exist_ok=True)
model.save("models/har_rnn_model.h5")

print("✅ RNN HAR model saved")
