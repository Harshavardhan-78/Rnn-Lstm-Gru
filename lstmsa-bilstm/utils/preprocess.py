import pickle

from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


MAX_WORDS = 10000
MAX_LEN = 50


def load_split(path):

    texts = []
    labels = []

    with open(
        path,
        encoding="utf-8"
    ) as f:

        for line in f:

            text, label = line.strip().split(";")

            texts.append(text)
            labels.append(label)

    return texts, labels


def load_data():

    train_texts, train_labels = load_split(
        "data/train.txt"
    )

    val_texts, val_labels = load_split(
        "data/val.txt"
    )

    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(
        train_texts
    )

    X_train = tokenizer.texts_to_sequences(
        train_texts
    )

    X_val = tokenizer.texts_to_sequences(
        val_texts
    )

    X_train = pad_sequences(
        X_train,
        maxlen=MAX_LEN
    )

    X_val = pad_sequences(
        X_val,
        maxlen=MAX_LEN
    )

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(
        train_labels
    )

    y_val = encoder.transform(
        val_labels
    )

    with open(
        "models/tokenizer.pkl",
        "wb"
    ) as f:

        pickle.dump(
            tokenizer,
            f
        )

    with open(
        "models/label_encoder.pkl",
        "wb"
    ) as f:

        pickle.dump(
            encoder,
            f
        )

    return (
        X_train,
        X_val,
        y_train,
        y_val
    )