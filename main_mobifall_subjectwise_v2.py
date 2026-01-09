#this is the training script
from src.mobifall_new.dataset_loader_mobifall_v2 import load_mobifall_subjectwise_v2
from sklearn.ensemble import RandomForestClassifier
import joblib, os

Xtr, ytr, _, _ = load_mobifall_subjectwise_v2("data/mobifall_new")

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=30,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

model.fit(Xtr, ytr)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/mobifall_fall_model_subjectwise_v2.pkl")

print("✅ Improved classical model saved")
