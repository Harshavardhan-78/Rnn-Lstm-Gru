from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import SimpleRNN
from tensorflow.keras.layers import Dense

from utils.preprocess import load_data

X_train, X_test, y_train, y_test, vocab_size = load_data()

model = Sequential([

    Embedding(
        vocab_size,
        128
    ),

    SimpleRNN(
        64
    ),

    Dense(
        1,
        activation="sigmoid"
    )

])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_data=(X_test, y_test)
)

model.save(
    "models/rnn.keras"
)