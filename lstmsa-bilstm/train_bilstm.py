from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout,
    Bidirectional
)

from utils.preprocess import load_data


X_train, X_val, y_train, y_val = load_data()

model = Sequential([

    Embedding(
        10000,
        128
    ),

    Bidirectional(
        LSTM(
            64
        )
    ),

    Dropout(
        0.3
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        6,
        activation="softmax"
    )

])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_data=(X_val, y_val)
)

model.save(
    "models/bilstm_emotion.keras"
)