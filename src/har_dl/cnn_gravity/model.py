import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    BatchNormalization,
    LayerNormalization,
    Activation,
    MaxPooling1D,
    SpatialDropout1D,
    Dropout,
    GRU,
    Dense
)
from tensorflow.keras.regularizers import l2


def build_model(input_shape=(128, 9), num_classes=6):
    """
    Refined CNN + GRU architecture for HAR
    """

    inputs = Input(shape=input_shape)

    # -------------------------------------------------
    # CNN BLOCK 1 – local motion patterns
    # -------------------------------------------------
    x = Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        kernel_regularizer=l2(1e-4)
    )(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = SpatialDropout1D(0.2)(x)

    # -------------------------------------------------
    # CNN BLOCK 2 – longer temporal patterns (dilated)
    # -------------------------------------------------
    x = Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        dilation_rate=2,              # 👈 longer temporal view
        kernel_regularizer=l2(1e-4)
    )(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = SpatialDropout1D(0.3)(x)

    # -------------------------------------------------
    # GRU – temporal dependencies
    # -------------------------------------------------
    x = LayerNormalization()(x)       # 👈 GRU stability
    x = GRU(
        units=48,                     # 👈 smaller = better generalization
        dropout=0.3,
        recurrent_dropout=0.3
    )(x)

    # -------------------------------------------------
    # Dense classifier
    # -------------------------------------------------
    x = Dense(
        64,
        activation="relu",
        kernel_regularizer=l2(1e-4)
    )(x)
    x = Dropout(0.4)(x)

    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    return model
