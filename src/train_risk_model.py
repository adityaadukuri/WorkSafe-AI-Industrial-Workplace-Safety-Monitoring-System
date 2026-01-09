import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import joblib

def train_risk_model(activity_probs, risk_labels):
    model = GradientBoostingClassifier(n_estimators=100)
    model.fit(activity_probs, risk_labels)

    joblib.dump(model, "risk_model.pkl")
    print("Risk model saved.")
