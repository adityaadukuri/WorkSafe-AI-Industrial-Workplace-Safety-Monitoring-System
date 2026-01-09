import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():
    signal_input = layers.Input(shape=(128, 6))
    stats_input = layers.Input(shape=(12,))  # mean+std for 6 axes

    x = layers.Conv1D(64, 5, activation="relu")(signal_input)
    x = layers.Conv1D(128, 5, activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)

    merged = layers.Concatenate()([x, stats_input])
    merged = layers.Dense(64, activation="relu")(merged)
    out = layers.Dense(6, activation="softmax")(merged)

    model = models.Model([signal_input, stats_input], out)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
