import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
MODEL_PATH = "models/har_activity_model.pkl"
DATASET_BASE = "data/har/dataset"

X_TEST = os.path.join(DATASET_BASE, "test", "X_test.txt")
Y_TEST = os.path.join(DATASET_BASE, "test", "y_test.txt")

# Load model
model = joblib.load(MODEL_PATH)

# Load test data
X_test = np.loadtxt(X_TEST)
y_test = np.loadtxt(Y_TEST).astype(int) - 1

# Predict
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"HAR Accuracy: {acc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

labels = [
    "Walking",
    "Upstairs",
    "Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("HAR Confusion Matrix")
plt.tight_layout()
plt.savefig("output/har_confusion_matrix.png")
plt.show()

# Detailed report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=labels))
