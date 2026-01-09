import tensorflow as tf
from sklearn.metrics import classification_report
from src.har_old.dataset_loader_har_inertial import load_har_inertial

BASE_PATH = "data/har/dataset"

X_test, y_test = load_har_inertial(BASE_PATH, split="test")

model = tf.keras.models.load_model("models/har_cnn_model.h5")

y_pred = model.predict(X_test).argmax(axis=1)

print("\nCNN HAR Classification Report\n")
print(classification_report(y_test, y_pred))
