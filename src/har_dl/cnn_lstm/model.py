import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_model(input_shape=(128, 6), num_classes=6):
    model = models.Sequential()

    # -------------------------
    # CNN block 1 (local patterns)
    # -------------------------
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        kernel_regularizer=regularizers.l2(1e-4)
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.SpatialDropout1D(0.2))

    # -------------------------
    # CNN block 2 (richer patterns)
    # -------------------------
    model.add(layers.Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        kernel_regularizer=regularizers.l2(1e-4)
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.SpatialDropout1D(0.3))

    # -------------------------
    # LSTM (temporal modeling)
    # -------------------------
    model.add(layers.LayerNormalization())
    model.add(layers.LSTM(
        units=64,                 # smaller = better generalization
        dropout=0.3,
        recurrent_dropout=0.3
    ))

    # -------------------------
    # Dense classifier
    # -------------------------
    model.add(layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4)
    ))
    model.add(layers.Dropout(0.4))

    model.add(layers.Dense(num_classes, activation="softmax"))

    # -------------------------
    # Compile
    # -------------------------
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
