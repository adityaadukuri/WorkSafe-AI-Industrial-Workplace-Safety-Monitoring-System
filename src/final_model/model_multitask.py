from tensorflow.keras.layers import (
    Input, Dense, Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def build_multitask_fusion_model(
    har_classes,
    wisdm2_classes
):
    # ===== Shared embedding input =====
    embedding_input = Input(shape=(128,), name="embedding_input")

    shared = Dense(256, activation="relu", kernel_regularizer=l2(1e-4))(embedding_input)
    shared = Dropout(0.5)(shared)
    shared = Dense(128, activation="relu", kernel_regularizer=l2(1e-4))(shared)

    # ===== HAR head =====
    har_out = Dense(
        har_classes,
        activation="softmax",
        name="har_head"
    )(shared)

    # ===== WISDM2 head =====
    wisdm2_out = Dense(
        wisdm2_classes,
        activation="softmax",
        name="wisdm2_head"
    )(shared)

    return Model(
        inputs=embedding_input,
        outputs=[har_out, wisdm2_out],
        name="FINAL_MODEL_MULTITASK"
    )
