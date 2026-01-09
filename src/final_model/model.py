from tensorflow.keras.layers import (
    Input, Dense, Dropout, Embedding, Flatten, Concatenate
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def build_fusion_model(num_classes, num_experts=2):
    # ===== Embedding input =====
    embedding_input = Input(shape=(128,), name="embedding_input")

    x = Dense(256, activation="relu", kernel_regularizer=l2(1e-4))(embedding_input)
    x = Dropout(0.5)(x)

    x = Dense(128, activation="relu", kernel_regularizer=l2(1e-4))(x)

    # ===== Expert ID input =====
    expert_input = Input(shape=(1,), name="expert_id")

    expert_embed = Embedding(
        input_dim=num_experts,
        output_dim=8,
        name="expert_embedding"
    )(expert_input)

    expert_embed = Flatten()(expert_embed)

    # ===== Fusion =====
    fused = Concatenate()([x, expert_embed])

    fused = Dense(128, activation="relu")(fused)
    fused = Dropout(0.5)(fused)

    output = Dense(
        num_classes,
        activation="softmax",
        name="final_classifier"
    )(fused)

    return Model(
        inputs=[embedding_input, expert_input],
        outputs=output,
        name="FINAL_MODEL"
    )
