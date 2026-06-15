import streamlit as st

st.set_page_config(
    page_title="Sequence Modeling Studio",
    layout="wide"
)

page = st.sidebar.radio(

    "Select Model",

    [
        "RNN",
        "LSTM",
        "GRU",
        "Comparison"
    ]

)

if page == "RNN":

    from pages.rnn_page import show

elif page == "LSTM":

    from pages.lstm_page import show

elif page == "GRU":

    from pages.gru_page import show

else:

    from pages.comparisonpage import show

show()