import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10000
MAX_LEN = 200


@st.cache_resource
def load_lstm():
    return load_model("models/lstm.keras")


@st.cache_resource
def get_word_index():
    word_index = imdb.get_word_index()
    # Shift by 3 to match how imdb.load_data() encodes words during training:
    # 0=padding, 1=start, 2=OOV, 3=unused — so real words start at index 4
    return {word: (idx + 3) for word, idx in word_index.items()}


def encode_review(review, word_index):
    sequence = []
    for word in review.lower().split():
        idx = word_index.get(word)
        # Only include the word if it exists in vocab AND is within VOCAB_SIZE
        # (matches the num_words=10000 cap used during training)
        if idx is not None and idx < VOCAB_SIZE:
            sequence.append(idx)
        # Out-of-vocab or out-of-range words are skipped, not replaced with 2,
        # because imdb.load_data(num_words=10000) also skips them during training
    return sequence


def show():

    st.title("LSTM Sentiment Analysis")

    model = load_lstm()
    word_index = get_word_index()

    with st.expander("Model limitations — read before testing", expanded=False):
        st.markdown("""
**This model may give wrong results in these cases:**
- **Negation**: `"not good"` → likely predicted as Positive (model ignores `not`)
- **Sarcasm**: `"oh great, another boring film"` → likely Positive (sees `great`)
- **Short input**: 1–3 word reviews are unreliable; use full sentences (8+ words)
- **Mixed sentiment**: `"great acting but terrible story"` → unpredictable
- **Rare words**: words outside the top 10,000 IMDB vocab are silently skipped
- **RNN-specific**: suffers most from long-range context loss due to vanishing gradients

See the **Comparison** page for a full breakdown of failure cases.
""")

    review = st.text_area("Enter Review")

    if st.button("Predict"):

        if not review.strip():
            st.warning("Please enter a review.")
            return

        sequence = encode_review(review, word_index)

        if not sequence:
            st.warning("No recognizable words found in the review.")
            return

        sequence = pad_sequences([sequence], maxlen=MAX_LEN)
        prediction = model.predict(sequence)

        score = prediction[0][0]
        st.write(f"Confidence: {score:.2%}")

        if score > 0.5:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")