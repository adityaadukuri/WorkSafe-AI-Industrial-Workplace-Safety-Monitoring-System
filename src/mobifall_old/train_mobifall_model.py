from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def train_mobifall_model(X, y):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        n_jobs=-1,
        random_state=42
    )

    model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/mobifall_fall_model.pkl")

    print("✅ MobiFall model saved")
