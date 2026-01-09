# tools/inspect_har_model.py

import os
import sys
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------------------------
# Make project root importable
# --------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# --------------------------------------------------
# PATHS (UPDATE ONLY IF YOU CHANGE FILE NAMES)
# --------------------------------------------------
MODEL_PATH = "models/har_activity_model_subjectwise_v2_changed_random_forest_params.pkl"
DATASET_BASE = "data/har/dataset"

X_TEST_PATH = os.path.join(DATASET_BASE, "test", "X_test.txt")
Y_TEST_PATH = os.path.join(DATASET_BASE, "test", "y_test.txt")
FEATURES_PATH = os.path.join(DATASET_BASE, "features.txt")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
model = joblib.load(MODEL_PATH)

print("\n================ HAR MODEL INSPECTION ================\n")

print("Model type:", type(model).__name__)
print("\nHyperparameters:")
for k, v in model.get_params().items():
    print(f"  {k}: {v}")

print("\nModel complexity:")
print("Number of trees:", len(model.estimators_))
print("Maximum depth:", model.max_depth)
print(
    "Approx total nodes:",
    sum(tree.tree_.node_count for tree in model.estimators_)
)

print("\n=====================================================\n")

# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------
X_test = np.loadtxt(X_TEST_PATH)
y_test = np.loadtxt(Y_TEST_PATH).astype(int) - 1  # labels start at 1 in HAR

print("Loaded test samples:", X_test.shape)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("\nTest Accuracy:", round(acc, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[
        "Walking",
        "Walking Upstairs",
        "Walking Downstairs",
        "Sitting",
        "Standing",
        "Laying"
    ]
))

# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("HAR Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()

labels = [
    "Walk",
    "Up",
    "Down",
    "Sit",
    "Stand",
    "Lay"
]

plt.xticks(range(6), labels, rotation=30)
plt.yticks(range(6), labels)

for i in range(6):
    for j in range(6):
        plt.text(j, i, cm[i, j],
                 ha="center", va="center", color="black")

plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "har_confusion_matrix.png")
plt.savefig(cm_path)
plt.close()

print("Confusion matrix saved to:", cm_path)

# --------------------------------------------------
# LOAD FEATURE NAMES
# --------------------------------------------------
with open(FEATURES_PATH, "r") as f:
    feature_names = [line.strip().split()[1] for line in f]

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------
importances = model.feature_importances_
top_idx = np.argsort(importances)[-15:][::-1]

print("\nTop 15 Important Features:")
for i in top_idx:
    print(f"{feature_names[i]:40s} -> {importances[i]:.6f}")

# --------------------------------------------------
# FEATURE IMPORTANCE PLOT
# --------------------------------------------------
plt.figure(figsize=(10, 6))
plt.barh(
    range(len(top_idx)),
    importances[top_idx][::-1]
)
plt.yticks(
    range(len(top_idx)),
    [feature_names[i] for i in top_idx][::-1]
)
plt.xlabel("Importance")
plt.title("Top Feature Importances (HAR)")
plt.tight_layout()

fi_path = os.path.join(OUTPUT_DIR, "har_feature_importance.png")
plt.savefig(fi_path)
plt.close()

print("\nFeature importance plot saved to:", fi_path)
print("\n================ INSPECTION COMPLETE =================\n")
