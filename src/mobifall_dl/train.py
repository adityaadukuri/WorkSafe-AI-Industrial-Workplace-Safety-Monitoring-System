from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from src.mobifall_dl.dataset import load_mobifall_dataset
from src.mobifall_dl.model import build_mobifall_expert


DATA_PATH = "data/mobifall"
MODEL_OUT = "models/mobifall_expert.h5"

print("Loading MobiFall dataset...")
X, y = load_mobifall_dataset(DATA_PATH)

print("X shape:", X.shape)

model = build_mobifall_expert(input_shape=X.shape[1:])

model.compile(
    optimizer=Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X,
    y,
    epochs=40,
    batch_size=128,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=6, restore_best_weights=True)]
)

model.save(MODEL_OUT)
print("✅ MobiFall expert saved:", MODEL_OUT)
