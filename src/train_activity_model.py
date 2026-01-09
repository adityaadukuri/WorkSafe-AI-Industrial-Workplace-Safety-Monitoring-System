from sklearn.ensemble import RandomForestClassifier
import joblib

def train_model(X, y):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        n_jobs=-1,
        random_state=42
    )
    model.fit(X, y)
    return model
