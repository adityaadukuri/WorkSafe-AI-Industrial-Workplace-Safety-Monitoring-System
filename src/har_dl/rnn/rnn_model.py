import tensorflow as tf
from tensorflow.keras import layers, models

def build_rnn_model(input_shape=(128, 6), num_classes=6, cell="lstm"):
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))

    if cell == "gru":
        model.add(layers.GRU(128))
    else:
        model.add(layers.LSTM(128))

    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
