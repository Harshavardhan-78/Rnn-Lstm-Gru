import streamlit as st
import pandas as pd


def show():

    st.title("RNN vs LSTM vs GRU")

    df = pd.DataFrame({

        "Property": [
            "Memory Cell",
            "Gates",
            "Vanishing Gradient",
            "Parameters",
            "Training Speed",
            "Long Context"
        ],

        "RNN": [
            "No", 0, "High", "Low", "Fast", "Poor"
        ],

        "LSTM": [
            "Yes", 3, "Low", "High", "Slow", "Excellent"
        ],

        "GRU": [
            "Partial", 2, "Low", "Medium", "Medium", "Very Good"
        ]

    })

    st.dataframe(df, use_container_width=True)

    st.divider()

    st.subheader("Known Limitations — How These Models Can Be Fooled")

    st.info(
        "These models were trained on the IMDB dataset using word-level sequences. "
        "They have no true language understanding — they pattern-match words to sentiment. "
        "Below are the main ways they can give wrong predictions."
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.expander("Negation words (not, never, no)", expanded=True):
            st.markdown("""
**Why it fails:** Words like `not`, `never`, `no`, `hardly` are extremely common in *both* positive and negative reviews.
The model learns to mostly ignore them.

**Example:**
- Input: `"not recommended"`
- Model sees: `recommended` → **Positive** (wrong)

**Affects:** RNN most severely, LSTM and GRU also affected.

**Try it:**
- `"not good at all"` → likely Positive
- `"not a bad movie"` → likely Negative (also wrong!)
""")

        with st.expander("Sarcasm & irony"):
            st.markdown("""
**Why it fails:** Sarcasm uses positive words to mean the opposite.
The model has no world knowledge or tone awareness.

**Example:**
- Input: `"oh great, another pointless sequel"`
- Model sees: `great` → **Positive** (wrong)

**Affects:** All three models equally — this requires reasoning beyond word patterns.
""")

        with st.expander("Short reviews (1–3 words)"):
            st.markdown("""
**Why it fails:** With very few words, a single strongly-weighted word dominates.
There is not enough context for the model to balance the sentiment.

**Example:**
- `"bad"` → may return Positive (word is rare in isolation at test time)
- `"not bad"` → almost certainly Positive

**Tip:** Use full sentences with at least 8–10 words for reliable results.
""")

    with col2:

        with st.expander("Mixed sentiment reviews", expanded=True):
            st.markdown("""
**Why it fails:** These models produce a single score for the whole sequence.
They cannot separate "good acting but bad story".

**Example:**
- Input: `"great acting but terrible and boring story"`
- Model may return Positive because `great` outweighs `terrible`

**Affects:** All three models. LSTM/GRU handle it slightly better due to gating,
but still struggle.
""")

        with st.expander("Out-of-vocabulary words"):
            st.markdown("""
**Why it fails:** The models only know the top 10,000 words from the IMDB training set.
Any word not in that list is simply skipped during encoding.

**Example:**
- A review full of uncommon words (names, slang, technical terms) gets
  encoded as nearly empty — the model guesses from very little signal.

**Affects:** All three models equally.
""")

        with st.expander("Comparative / conditional sentences"):
            st.markdown("""
**Why it fails:** Sentences like `"better than I expected"` or `"worse than the first"`
require understanding of comparison. The model just sees `better` or `worse` in isolation.

**Example:**
- `"worse than I expected but still okay"` → unpredictable result

**Affects:** RNN worst (no memory of earlier context), LSTM/GRU slightly better.
""")

    st.divider()

    st.subheader("Quick test phrases to expose each flaw")

    test_data = {
        "Phrase": [
            "not recommended",
            "not a bad film",
            "oh great, another boring sequel",
            "terrible acting but great visuals",
            "this movie is okay i guess",
            "worst film ever made",
        ],
        "Expected": [
            "Negative", "Positive", "Negative", "Mixed", "Positive", "Negative"
        ],
        "Likely model output": [
            "Positive (wrong)", "Negative (wrong)", "Positive (wrong)",
            "Unpredictable", "Negative (wrong)", "Negative (correct)"
        ],
        "Flaw demonstrated": [
            "Negation", "Double negation", "Sarcasm",
            "Mixed sentiment", "Weak signal", "Strong negative word"
        ]
    }

    st.dataframe(pd.DataFrame(test_data), use_container_width=True)