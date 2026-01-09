import numpy as np
import os
import joblib

from src.dataset_loader_uci import load_uci_har
from src.dataset_loader_mobifall import load_mobifall
from src.train_activity_model import train_model

# -------------------------
# CORRECT DATASET PATHS
# -------------------------
UCI_BASE = "data/har/dataset"
MOBIFALL_BASE = "data/mobifall"

# -------------------------
# LOAD DATA
# -------------------------
X_uci, y_uci = load_uci_har(UCI_BASE, split="train")
X_mobi, y_mobi = load_mobifall(MOBIFALL_BASE)

print("UCI HAR shape:", X_uci.shape)
print("MobiFall shape:", X_mobi.shape)

# -------------------------
# MERGE DATASETS
# -------------------------
X = np.vstack((X_uci, X_mobi))
y = np.hstack((y_uci, y_mobi))

print("Combined dataset shape:", X.shape)
print("Dataset IDs:", np.unique(X[:, -1], return_counts=True))

# -------------------------
# TRAIN MODEL
# -------------------------
model = train_model(X, y)

# -------------------------
# SAVE MODEL
# -------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/activity_model_multi.pkl")

print("✅ Multi-dataset model trained and saved")
