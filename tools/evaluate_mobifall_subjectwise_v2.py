# ============================================================
# WorkSafe AI – MobiFall Subject-wise Evaluation (Option B)
# ============================================================

# -------------------------
# PATH SETUP (CRITICAL)
# -------------------------
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# -------------------------
# STANDARD LIBRARIES
# -------------------------
import numpy as np
import joblib

# -------------------------
# METRICS
# -------------------------
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# -------------------------
# VISUALIZATION
# -------------------------
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# MOBIFALL NEW (V2 PIPELINE)
# -------------------------
from src.mobifall_new.dataset_loader_mobifall_v2 import load_mobifall_subjectwise_v2


# ============================================================
# MAIN
# ============================================================
def main():

    # -------------------------
    # LOAD DATA (SUBJECT-WISE)
    # -------------------------
    X_train, y_train, X_test, y_test = load_mobifall_subjectwise_v2(
        base_path="data/mobifall"
    )

    print("Train samples:", X_train.shape)
    print("Test samples:", X_test.shape)

    # -------------------------
    # LOAD TRAINED MODEL
    # -------------------------
    model_path = "models/mobifall_fall_model_subjectwise_v2.pkl"
    model = joblib.load(model_path)

    print("Loaded model:", model)

    # -------------------------
    # PREDICTION
    # -------------------------
    y_pred = model.predict(X_test)

    # -------------------------
    # METRICS
    # -------------------------
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nSubject-wise MobiFall Accuracy (v2): {accuracy:.4f}\n")

    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # -------------------------
    # CONFUSION MATRIX
    # -------------------------
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("MobiFall Subject-wise Confusion Matrix (v2)")
    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/mobifall_subjectwise_v2_confusion_matrix.png")
    plt.show()


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()
