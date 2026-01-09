import os
import sys
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------
# FIX IMPORT PATH
# -------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.har_old.dataset_loader_har_inertial import load_har_inertial
from src.feature_extraction import extract_features

# -------------------------
# PATHS
# -------------------------
DATASET_BASE = "data/har/dataset"
MODEL_PATH = "models/har_inertial_rf.pkl"
OUTPUT_DIR = "outputs"

LABEL_MAP = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

# -------------------------
# LOAD MODEL
# -------------------------
model = joblib.load(MODEL_PATH)
print("Loaded model:", MODEL_PATH)

# -------------------------
# LOAD TEST DATA (RAW)
# -------------------------
X_test_raw, y_test = load_har_inertial(DATASET_BASE, split="test")

print("Raw X_test shape:", X_test_raw.shape)

# -------------------------
# FEATURE EXTRACTION
# -------------------------
X_test_feat = np.array([
    extract_features(window) for window in X_test_raw
])

print("Extracted feature shape:", X_test_feat.shape)

# -------------------------
# PREDICT
# -------------------------
y_pred = model.predict(X_test_feat)

# -------------------------
# METRICS
# -------------------------
acc = accuracy_score(y_test, y_pred)
print("\nHAR INERTIAL MODEL")
print("Accuracy:", round(acc, 4))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=LABEL_MAP))

# -------------------------
# CONFUSION MATRIX
# -------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=LABEL_MAP,
    yticklabels=LABEL_MAP
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("HAR Inertial Model – Confusion Matrix")
plt.tight_layout()

os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.savefig(os.path.join(OUTPUT_DIR, "har_inertial_confusion_matrix.png"))
plt.close()

print("Confusion matrix saved to outputs/har_inertial_confusion_matrix.png")
