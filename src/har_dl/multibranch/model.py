import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, ReLU,
    GlobalAveragePooling1D, Dense, Dropout, Concatenate
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def conv_block(x, filters, kernel_size):
    x = Conv1D(
        filters,
        kernel_size,
        padding="same",
        kernel_regularizer=l2(1e-4)
    )(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    return x


def build_multibranch_model(timesteps, num_classes):
    # ===== Motion Branch (body acc + gyro) =====
    motion_input = Input(shape=(timesteps, 6), name="motion_input")
    m = conv_block(motion_input, 64, 5)
    m = conv_block(m, 128, 3)
    m = conv_block(m, 128, 3)
    m = GlobalAveragePooling1D()(m)
    m = Dropout(0.5)(m)

    # ===== Posture / Gravity Branch =====
    posture_input = Input(shape=(timesteps, 3), name="posture_input")
    p = conv_block(posture_input, 32, 5)
    p = conv_block(p, 64, 3)
    p = GlobalAveragePooling1D()(p)
    p = Dropout(0.5)(p)

    # ===== Fusion =====
    fused = Concatenate(name="fusion")([m, p])

    # 🔑 EMBEDDING LAYER (THIS IS THE CHANGE)
    embedding = Dense(
        128,
        activation="relu",
        kernel_regularizer=l2(1e-4),
        name="embedding"
    )(fused)

    embedding = Dropout(0.5)(embedding)

    # ===== Classification Head =====
    output = Dense(
        num_classes,
        activation="softmax",
        name="classifier"
    )(embedding)

    return Model(
        inputs=[motion_input, posture_input],
        outputs=output,
        name="multibranch_inertial_expert"
    )
