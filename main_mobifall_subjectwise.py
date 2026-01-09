from src.mobifall_old.dataset_loader_mobifall import load_numeric_txt
from src.mobifall_old.feature_extraction import extract_features
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import os
import joblib

WINDOW = 128
STEP = 64


def sliding_window(data):
    return [data[i:i+WINDOW] for i in range(0, len(data)-WINDOW, STEP)]


def load_mobifall_train_subjectwise(base_path):
    X, y = [], []

    for subject in os.listdir(base_path):
        subj_path = os.path.join(base_path, subject)
        if not os.path.isdir(subj_path):
            continue

        try:
            subj_id = int(subject.replace("sub", ""))
        except ValueError:
            continue

        if subj_id > 20:
            continue  # TRAIN ONLY sub1–sub20

        for label_name, label in [("FALLS", 1), ("ADL", 0)]:
            label_path = os.path.join(subj_path, label_name)
            if not os.path.exists(label_path):
                continue

            for root, _, files in os.walk(label_path):
                for file in files:
                    if "acc" not in file.lower():
                        continue
                    if not file.lower().endswith(".txt"):
                        continue

                    acc = load_numeric_txt(os.path.join(root, file))
                    if acc.ndim != 2 or acc.shape[1] < 3:
                        continue

                    acc = acc[:, :3]
                    for w in sliding_window(acc):
                        window6 = np.hstack((w, np.zeros_like(w)))
                        X.append(extract_features(window6))
                        y.append(label)

    return np.array(X), np.array(y)


# -------------------------
# TRAIN SUBJECT-WISE MODEL
# -------------------------
X_train, y_train = load_mobifall_train_subjectwise("data/mobifall")

print("Training samples:", X_train.shape)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=25,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/mobifall_fall_model_subjectwise.pkl")

print("✅ Subject-wise MobiFall model saved")
