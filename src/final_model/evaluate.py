import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from src.final_model.dataset import load_fusion_dataset


# ================= LOAD MODEL =================
print("Loading FINAL_MODEL...")
model = load_model("models/final_model.h5")


# ================= LOAD DATA =================
print("Loading fusion dataset...")
X, y_true, expert_id = load_fusion_dataset()


# ================= LABEL ENCODING =================
unique_labels = sorted(set(y_true))
label_map = {lab: i for i, lab in enumerate(unique_labels)}
y_encoded = np.array([label_map[l] for l in y_true])


# ================= PREDICTION =================
print("Running inference...")
y_pred_probs = model.predict([X, expert_id], batch_size=256)
y_pred = np.argmax(y_pred_probs, axis=1)


# ================= METRICS =================
print("\n📊 Accuracy")
print(accuracy_score(y_encoded, y_pred))

print("\n📊 Classification Report")
print(classification_report(y_encoded, y_pred))

print("\n🧩 Confusion Matrix")
print(confusion_matrix(y_encoded, y_pred))
