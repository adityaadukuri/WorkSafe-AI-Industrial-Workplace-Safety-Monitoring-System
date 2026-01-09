import os
import joblib
from sklearn.ensemble import RandomForestClassifier

from src.har_old.dataset_loader_har_features import load_har_features


def train_har_model_features():
    # -------------------------
    # 1. LOAD FEATURE DATA
    # -------------------------
    X_train, y_train = load_har_features(
        base_path="data/har/dataset",
        split="train"
    )

    print("HAR FEATURES")
    print("X_train shape:", X_train.shape)  # (N, 561)
    print("y_train shape:", y_train.shape)

    # -------------------------
    # 2. TRAIN RANDOM FOREST
    # -------------------------
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train, y_train)

    # -------------------------
    # 3. SAVE MODEL
    # -------------------------
    os.makedirs("models", exist_ok=True)
    model_path = "models/har_features_rf.pkl"

    joblib.dump(model, model_path)

    print(f"✅ HAR feature-based model saved to: {model_path}")


if __name__ == "__main__":
    train_har_model_features()
