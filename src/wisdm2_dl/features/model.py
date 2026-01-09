from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def build_feature_expert(input_dim, num_classes):
    inputs = Input(shape=(input_dim,), name="feature_input")

    x = Dense(256, activation="relu", kernel_regularizer=l2(1e-4))(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    x = Dense(128, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)

    # ===== EMBEDDING (CRITICAL) =====
    embedding = Dense(
        128,
        activation="relu",
        kernel_regularizer=l2(1e-4),
        name="embedding"
    )(x)

    embedding = Dropout(0.5)(embedding)

    output = Dense(
        num_classes,
        activation="softmax",
        name="classifier"
    )(embedding)

    return Model(
        inputs=inputs,
        outputs=output,
        name="wisdm2_feature_expert"
    )
