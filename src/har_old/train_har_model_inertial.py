import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.har_old.dataset_loader_har_inertial import load_har_inertial
from src.feature_extraction import extract_features


def train_har_model_inertial():
    # -------------------------
    # 1. LOAD RAW INERTIAL DATA
    # -------------------------
    X_train, y_train = load_har_inertial(
        base_path="data/har/dataset",
        split="train"
    )

    print("HAR INERTIAL")
    print("Raw X_train shape:", X_train.shape)  # (N, 128, 6)
    print("y_train shape:", y_train.shape)

    # -------------------------
    # 2. FEATURE EXTRACTION
    # -------------------------
    X_feat = np.array([
        extract_features(window) for window in X_train
    ])

    print("Extracted feature matrix shape:", X_feat.shape)

    # -------------------------
    # 3. TRAIN RANDOM FOREST
    # -------------------------
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_feat, y_train)

    # -------------------------
    # 4. SAVE MODEL
    # -------------------------
    os.makedirs("models", exist_ok=True)
    model_path = "models/har_inertial_rf.pkl"

    joblib.dump(model, model_path)

    print(f"✅ HAR inertial-based model saved to: {model_path}")


if __name__ == "__main__":
    train_har_model_inertial()
