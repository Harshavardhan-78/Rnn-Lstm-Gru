import streamlit as st
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


MAX_LEN = 50


@st.cache_resource
def load_bilstm():

    return load_model(
        "models/bilstm_emotion.keras"
    )


def show():

    st.title(
        "BiLSTM Emotion Classification"
    )

    text = st.text_area(
        "Enter Text"
    )

    if st.button(
        "Predict Emotion"
    ):

        with open(
            "models/tokenizer.pkl",
            "rb"
        ) as f:

            tokenizer = pickle.load(
                f
            )

        with open(
            "models/label_encoder.pkl",
            "rb"
        ) as f:

            encoder = pickle.load(
                f
            )

        seq = tokenizer.texts_to_sequences(
            [text]
        )

        seq = pad_sequences(
            seq,
            maxlen=MAX_LEN
        )

        model = load_bilstm()

        pred = model.predict(
            seq,
            verbose=0
        )

        emotion = encoder.inverse_transform(
            [np.argmax(pred)]
        )[0]

        confidence = np.max(pred)

        st.success(
            f"Emotion : {emotion}"
        )

        st.info(
            f"Confidence : {confidence:.2%}"
        )