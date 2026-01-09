import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from src.mobifall_old.dataset_loader_mobifall import load_numeric_txt
from src.mobifall_old.feature_extraction import extract_features

WINDOW = 128
STEP = 64


def sliding_window(data):
    windows = []
    for i in range(0, len(data) - WINDOW, STEP):
        windows.append(data[i:i + WINDOW])
    return windows


def load_mobifall_subjectwise(base_path):
    X_train, y_train = [], []
    X_test, y_test = [], []

    for subject in os.listdir(base_path):
        subj_path = os.path.join(base_path, subject)
        if not os.path.isdir(subj_path):
            continue

        # subject number
        try:
            subj_id = int(subject.replace("sub", ""))
        except ValueError:
            continue

        is_train = subj_id <= 20  # sub1–sub20 train, rest test

        for label_name, label in [("FALLS", 1), ("ADL", 0)]:
            label_path = os.path.join(subj_path, label_name)
            if not os.path.exists(label_path):
                continue

            for root, _, files in os.walk(label_path):
                for file in files:
                    if not file.lower().endswith(".txt"):
                        continue
                    if "acc" not in file.lower():
                        continue

                    file_path = os.path.join(root, file)
                    acc = load_numeric_txt(file_path)

                    if acc.ndim != 2 or acc.shape[1] < 3:
                        continue

                    acc = acc[:, :3]

                    windows = sliding_window(acc)
                    for w in windows:
                        # pad gyro with zeros
                        window6 = np.hstack((w, np.zeros_like(w)))
                        feats = extract_features(window6)

                        if is_train:
                            X_train.append(feats)
                            y_train.append(label)
                        else:
                            X_test.append(feats)
                            y_test.append(label)

    return (
        np.array(X_train),
        np.array(y_train),
        np.array(X_test),
        np.array(y_test),
    )


# -------------------------
# LOAD SUBJECT-WISE DATA
# -------------------------
X_train, y_train, X_test, y_test = load_mobifall_subjectwise("data/mobifall")

print("Train samples:", X_train.shape)
print("Test samples:", X_test.shape)

# -------------------------
# LOAD MODEL
# -------------------------
model = joblib.load("models/mobifall_fall_model_subjectwise.pkl")

# -------------------------
# EVALUATION
# -------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nSubject-wise MobiFall Accuracy: {acc:.4f}")

cm = confusion_matrix(y_test, y_pred)

labels = ["ADL (Safe)", "Fall / Unsafe"]

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=labels,
    yticklabels=labels
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("MobiFall Subject-wise Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/mobifall_confusion_matrix_subjectwise.png")
plt.show()

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=labels))
