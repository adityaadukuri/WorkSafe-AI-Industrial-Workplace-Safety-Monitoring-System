# tools/inspect_mobifall_model.py

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    recall_score
)

# -------------------------
# PATHS
# -------------------------
#MODEL_PATH = "models/mobifall_fall_model_subjectwise_v2_changed_params.pkl"
MODEL_PATH = "models/mobifall_fall_model_subjectwise_v2.pkl"
DATASET_BASE = "data/mobifall"

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# LOAD MODEL
# -------------------------
model = joblib.load(MODEL_PATH)

print("\n================ MOBIFALL MODEL INSPECTION ================")
print("Model type:", type(model).__name__)
print("\nHyperparameters:")
for k, v in model.get_params().items():
    print(f"  {k}: {v}")

print("\nModel complexity:")
print("Number of trees:", len(model.estimators_))
print("Maximum depth:", model.max_depth)
print("Approx total nodes:",
      sum(tree.tree_.node_count for tree in model.estimators_))
print("==========================================================\n")

# -------------------------
# LOAD SUBJECT-WISE DATA
# -------------------------
from src.mobifall_new.dataset_loader_mobifall_v2 import (
    load_mobifall_subjectwise_v2
)

X_train, y_train, X_test, y_test = load_mobifall_subjectwise_v2(DATASET_BASE)

print("Train samples:", X_train.shape)
print("Test samples :", X_test.shape)

# -------------------------
# EVALUATION
# -------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
recall_fall = recall_score(y_test, y_pred, pos_label=1)

print("\nOverall Accuracy:", round(acc, 4))
print("Fall Recall (CRITICAL):", round(recall_fall, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["ADL (Safe)", "Fall (Unsafe)"]
))

# -------------------------
# CONFUSION MATRIX
# -------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Reds")
plt.title("MobiFall Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()

labels = ["ADL", "Fall"]
plt.xticks([0, 1], labels)
plt.yticks([0, 1], labels)

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j],
                 ha="center", va="center", color="black")

plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "mobifall_confusion_matrix.png")
plt.savefig(cm_path)
plt.close()

print("Confusion matrix saved to:", cm_path)

# -------------------------
# FEATURE IMPORTANCE
# -------------------------
importances = model.feature_importances_
top_idx = np.argsort(importances)[-15:][::-1]

print("\nTop 15 Important Feature INDICES:")
for i in top_idx:
    print(f"Feature {i:02d}  ->  importance = {importances[i]:.6f}")

# -------------------------
# FEATURE IMPORTANCE PLOT
# -------------------------
plt.figure(figsize=(9, 6))
plt.barh(range(len(top_idx)), importances[top_idx][::-1])
plt.yticks(
    range(len(top_idx)),
    [f"Feature {i}" for i in top_idx][::-1]
)
plt.xlabel("Importance")
plt.title("Top Feature Importances (MobiFall)")
plt.tight_layout()

fi_path = os.path.join(OUTPUT_DIR, "mobifall_feature_importance.png")
plt.savefig(fi_path)
plt.close()

print("Feature importance plot saved to:", fi_path)
print("\n=============== INSPECTION COMPLETE =================\n")
