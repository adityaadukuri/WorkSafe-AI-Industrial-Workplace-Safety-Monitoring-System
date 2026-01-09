from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, ReLU,
    GlobalAveragePooling1D, Dense, Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def build_mobifall_expert(input_shape):
    inputs = Input(shape=input_shape, name="inertial_input")

    x = Conv1D(64, 5, padding="same", kernel_regularizer=l2(1e-4))(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    x = Conv1D(128, 5, padding="same", kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.5)(x)

    embedding = Dense(
        128,
        activation="relu",
        kernel_regularizer=l2(1e-4),
        name="embedding"
    )(x)

    output = Dense(1, activation="sigmoid", name="fall_output")(embedding)

    return Model(inputs, output, name="mobifall_expert")
