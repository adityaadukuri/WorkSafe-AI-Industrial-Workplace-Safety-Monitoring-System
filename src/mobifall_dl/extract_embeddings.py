import numpy as np
from tensorflow.keras.models import load_model, Model

from src.mobifall_dl.dataset import load_mobifall_dataset


MODEL_PATH = "models/mobifall_expert.h5"
DATA_PATH = "data/mobifall"
OUT_DIR = "embeddings_output"

print("Loading model...")
model = load_model(MODEL_PATH)

embed_model = Model(
    inputs=model.input,
    outputs=model.get_layer("embedding").output
)

X, y = load_mobifall_dataset(DATA_PATH)

embeddings = embed_model.predict(X, batch_size=256)

np.save(f"{OUT_DIR}/mobifall_embeddings.npy", embeddings)
np.save(f"{OUT_DIR}/mobifall_labels.npy", y)

print("Embeddings shape:", embeddings.shape)
print("✅ MobiFall embeddings saved.")
