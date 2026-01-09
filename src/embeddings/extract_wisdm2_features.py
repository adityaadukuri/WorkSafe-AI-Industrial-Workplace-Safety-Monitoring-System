import numpy as np
from tensorflow.keras.models import load_model, Model

from src.wisdm2_dl.features.arff_feature_loader import (
    load_wisdm2_feature_dataset
)

# ================= PATHS =================
MODEL_PATH = "models/wisdm2_feature_expert.h5"
DATA_PATH = "data/wisdm2/wisdm-dataset/arff_files"
OUT_DIR = "embeddings_output"


# ================= LOAD MODEL =================
print("Loading WISDM2 feature expert...")
model = load_model(MODEL_PATH)

embedding_model = Model(
    inputs=model.input,
    outputs=model.get_layer("embedding").output
)

print("Embedding model ready.")


# ================= LOAD DATA =================
print("Loading WISDM2 features...")
X, labels = load_wisdm2_feature_dataset(DATA_PATH)


# ================= EXTRACT EMBEDDINGS =================
print("Extracting embeddings...")
embeddings = embedding_model.predict(X, batch_size=256)


# ================= SAVE =================
import os
os.makedirs(OUT_DIR, exist_ok=True)

np.save(f"{OUT_DIR}/wisdm2_embeddings.npy", embeddings)
np.save(f"{OUT_DIR}/wisdm2_labels.npy", labels)

print("Embeddings shape:", embeddings.shape)
print("✅ Saved:")
print(" - embeddings_output/wisdm2_embeddings.npy")
print(" - embeddings_output/wisdm2_labels.npy")
