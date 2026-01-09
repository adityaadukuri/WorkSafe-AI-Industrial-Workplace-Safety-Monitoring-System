import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.mobifall_new.dataset_loader_mobifall_v2 import (
    load_mobifall_subjectwise_v2
)

# -----------------------------
# CONFIG
# -----------------------------
DATASET_BASE = "data/mobifall"
MODEL_SAVE_PATH = "models/mobifall_fall_model_subjectwise_v2.pkl"

# -----------------------------
# TRAINING FUNCTION
# -----------------------------
def train_mobifall_model_v2():
    print("📥 Loading MobiFall (NEW pipeline, subject-wise split)...")

    X_train, y_train, X_test, y_test = load_mobifall_subjectwise_v2(DATASET_BASE)

    print(f"Train samples: {X_train.shape}")
    print(f"Test samples : {X_test.shape}")

    # -----------------------------
    # MODEL
    # -----------------------------
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    )

    print("🧠 Training Random Forest (NEW)...")
    model.fit(X_train, y_train)

    # -----------------------------
    # QUICK SANITY CHECK
    # -----------------------------
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"✅ Subject-wise validation accuracy (NEW): {acc:.4f}")

    # -----------------------------
    # SAVE MODEL
    # -----------------------------
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_SAVE_PATH)

    print(f"💾 Model saved to: {MODEL_SAVE_PATH}")


# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    train_mobifall_model_v2()
