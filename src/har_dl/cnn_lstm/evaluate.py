import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

from src.har_old.dataset_loader_har_inertial import load_har_inertial

# -------------------------
# Load test data
# -------------------------
Xte, yte = load_har_inertial("data/har/dataset", "test")

# -------------------------
# Load best model
# -------------------------
model = tf.keras.models.load_model("models/har_cnn_lstm_best.h5")

# -------------------------
# Evaluate
# -------------------------
loss, acc = model.evaluate(Xte, yte, verbose=0)
print(f"Test accuracy: {acc:.4f}")
print(f"Test loss: {loss:.4f}")

# -------------------------
# Detailed metrics
# -------------------------
y_pred = model.predict(Xte)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\nClassification Report:")
print(classification_report(yte, y_pred_classes))

print("\nConfusion Matrix:")
print(confusion_matrix(yte, y_pred_classes))
