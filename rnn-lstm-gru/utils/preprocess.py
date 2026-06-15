from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10000
MAX_LEN = 200


def load_data():

    (X_train, y_train), (X_test, y_test) = imdb.load_data(
        num_words=VOCAB_SIZE
    )

    X_train = pad_sequences(
        X_train,
        maxlen=MAX_LEN
    )

    X_test = pad_sequences(
        X_test,
        maxlen=MAX_LEN
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        VOCAB_SIZE
    )