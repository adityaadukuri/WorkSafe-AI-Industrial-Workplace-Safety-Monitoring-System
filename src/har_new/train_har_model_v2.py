# src/har_new/train_har_model_v2.py

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.har_new.dataset_loader_har_v2 import load_har_subjectwise


MODEL_PATH = "models/har_activity_model_subjectwise_v2_changed_random_forest_params.pkl"
DATASET_BASE = "data/har/dataset"


def train_har_model_subjectwise():
    print("🔹 Loading HAR dataset (SUBJECT-WISE split / NEW model)...")

    X_train, y_train, _, _ = load_har_subjectwise(DATASET_BASE)

    print("Training samples:", X_train.shape)

    model = RandomForestClassifier(
        n_estimators=600,          # tuned
        max_depth=20,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42
    )

    print("🔹 Training Random Forest (subject-wise)...")
    model.fit(X_train, y_train)

    artifact = {
        "model": model,
        "dataset": "HAR",
        "version": "new",
        "split_type": "subject-wise",
        "n_train_samples": X_train.shape[0],
        "n_features": X_train.shape[1],
        "hyperparameters": model.get_params()
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    print(f"✅ HAR NEW model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_har_model_subjectwise()
