import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from src.final_model.dataset import load_fusion_dataset
from src.final_model.model_multitask import build_multitask_fusion_model


# ================= LOAD DATA =================
import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from src.final_model.dataset import load_fusion_dataset
from src.final_model.model_multitask import build_multitask_fusion_model


# ================= LOAD DATA =================
print("Loading fusion dataset...")
X, y, expert_id = load_fusion_dataset()

N = X.shape[0]

har_mask = expert_id == 0
wisdm_mask = expert_id == 1


# ================= LABEL ENCODING =================
# HAR
har_labels = sorted(set(y[har_mask]))
har_map = {l: i for i, l in enumerate(har_labels)}
har_classes = len(har_labels)

y_har_full = np.zeros((N, har_classes))
y_har_full[har_mask] = to_categorical(
    [har_map[l] for l in y[har_mask]],
    num_classes=har_classes
)

har_sample_weight = har_mask.astype(float)

# WISDM2
wisdm_labels = sorted(set(y[wisdm_mask]))
wisdm_map = {l: i for i, l in enumerate(wisdm_labels)}
wisdm_classes = len(wisdm_labels)

y_wisdm_full = np.zeros((N, wisdm_classes))
y_wisdm_full[wisdm_mask] = to_categorical(
    [wisdm_map[l] for l in y[wisdm_mask]],
    num_classes=wisdm_classes
)

wisdm_sample_weight = wisdm_mask.astype(float)


print("HAR samples:", har_mask.sum(), "classes:", har_classes)
print("WISDM2 samples:", wisdm_mask.sum(), "classes:", wisdm_classes)


# ================= MODEL =================
model = build_multitask_fusion_model(
    har_classes=har_classes,
    wisdm2_classes=wisdm_classes,
)

model.compile(
    optimizer=Adam(1e-3),
    loss={
        "har_head": "categorical_crossentropy",
        "wisdm2_head": "categorical_crossentropy",
    },
    metrics={
        "har_head": "accuracy",
        "wisdm2_head": "accuracy",
    },
)

model.summary()


# ================= TRAIN =================
model.fit(
    X,
    {
        "har_head": y_har_full,
        "wisdm2_head": y_wisdm_full,
    },
    sample_weight={
        "har_head": har_sample_weight,
        "wisdm2_head": wisdm_sample_weight,
    },
    epochs=40,
    batch_size=256,
    validation_split=0.2,
    callbacks=[EarlyStopping(patience=6, restore_best_weights=True)],
)

model.save("models/final_model_multitask.h5")
print("✅ FINAL_MODEL_MULTITASK saved: models/final_model_multitask.h5")
