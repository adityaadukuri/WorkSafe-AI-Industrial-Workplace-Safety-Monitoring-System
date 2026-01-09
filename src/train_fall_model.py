from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

def train_fall_detector(X, y):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        n_jobs=-1,
        random_state=42
    )

    model.fit(Xtr, ytr)

    print(classification_report(yte, model.predict(Xte)))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/fall_model.pkl")

    print("Fall model saved.")
