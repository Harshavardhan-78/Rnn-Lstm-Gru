import streamlit as st
import pandas as pd

def show():

    st.title("LSTM vs Bidirectional LSTM")

    st.markdown("---")

    comparison_df = pd.DataFrame({

        "Property":[
            "Direction",
            "Hidden States",
            "Context Window",
            "Memory Retention",
            "Parameters",
            "Training Time",
            "Inference Time",
            "Sequence Understanding",
            "Long-Term Dependency",
            "Expected Accuracy"
        ],

        "LSTM":[
            "Forward",
            "1",
            "Past Only",
            "High",
            "Medium",
            "Fast",
            "Fast",
            "Good",
            "Good",
            "85-90%"
        ],

        "Bi-LSTM":[
            "Forward + Backward",
            "2",
            "Past + Future",
            "Very High",
            "High",
            "Slower",
            "Moderate",
            "Excellent",
            "Excellent",
            "88-93%"
        ]
    })

    st.subheader("Technical Comparison")

    st.dataframe(
        comparison_df,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Architecture Comparison")

    col1, col2 = st.columns(2)

    with col1:

        st.info("""
### LSTM

Input Sequence

↓

Embedding Layer

↓

LSTM Layer

↓

Dense Layer

↓

Emotion Prediction
""")

    with col2:

        st.success("""
### Bidirectional LSTM

Input Sequence

↓

Embedding Layer

↓

Forward LSTM

+

Backward LSTM

↓

Concatenation

↓

Dense Layer

↓

Emotion Prediction
""")

    st.markdown("---")

    st.subheader("Memory Flow")

    col1, col2 = st.columns(2)

    with col1:

        st.code("""
Sentence:

I am feeling very happy today

LSTM Processes:

I → am → feeling → very → happy → today
""")

    with col2:

        st.code("""
Sentence:

I am feeling very happy today

Forward:
I → am → feeling → very → happy → today

Backward:
today ← happy ← very ← feeling ← am ← I
""")

    st.markdown("---")

    st.subheader("Parameter Analysis")

    metrics = pd.DataFrame({

        "Metric":[
            "Number of Directions",
            "Memory Cells",
            "Computational Cost",
            "Context Coverage"
        ],

        "LSTM":[
            1,
            1,
            "Medium",
            "50%"
        ],

        "Bi-LSTM":[
            2,
            2,
            "High",
            "100%"
        ]
    })

    st.table(metrics)

    st.markdown("---")

    st.subheader("Use Cases")

    usecase_df = pd.DataFrame({

        "Application":[
            "Emotion Classification",
            "Named Entity Recognition",
            "Machine Translation",
            "Speech Recognition",
            "Sentiment Analysis",
            "Text Classification"
        ],

        "LSTM":[
            "✓",
            "✓",
            "✓",
            "✓",
            "✓",
            "✓"
        ],

        "Bi-LSTM":[
            "✓✓",
            "✓✓",
            "✓✓",
            "✓✓",
            "✓✓",
            "✓✓"
        ]
    })

    st.dataframe(
        usecase_df,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Conclusion")

    st.success("""
Bi-LSTM generally performs better because it captures information
from both past and future contexts.

For emotion classification, where the meaning of a word often depends
on surrounding words, Bidirectional LSTM typically achieves higher
accuracy than a standard LSTM.
""")