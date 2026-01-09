import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, accuracy_score

from src.final_model.dataset import load_fusion_dataset


print("Loading multitask model...")
model = load_model("models/final_model_multitask.h5")

X, y, expert_id = load_fusion_dataset()

har_mask = expert_id == 0
wisdm_mask = expert_id == 1

# Predictions
har_pred, wisdm_pred = model.predict(X, batch_size=256)

# HAR evaluation
print("\n===== HAR RESULTS =====")
har_true = y[har_mask]
har_pred_cls = np.argmax(har_pred[har_mask], axis=1)

har_labels = sorted(set(har_true))
har_map = {l: i for i, l in enumerate(har_labels)}
har_true_enc = np.array([har_map[l] for l in har_true])

print("Accuracy:", accuracy_score(har_true_enc, har_pred_cls))
print(classification_report(har_true_enc, har_pred_cls))

# WISDM2 evaluation
print("\n===== WISDM2 RESULTS =====")
wisdm_true = y[wisdm_mask]
wisdm_pred_cls = np.argmax(wisdm_pred[wisdm_mask], axis=1)

wisdm_labels = sorted(set(wisdm_true))
wisdm_map = {l: i for i, l in enumerate(wisdm_labels)}
wisdm_true_enc = np.array([wisdm_map[l] for l in wisdm_true])

print("Accuracy:", accuracy_score(wisdm_true_enc, wisdm_pred_cls))
print(classification_report(wisdm_true_enc, wisdm_pred_cls))
