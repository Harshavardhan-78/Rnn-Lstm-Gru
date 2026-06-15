import streamlit as st

st.set_page_config(
    page_title="Emotion Classification Studio",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>

.main-title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#4CAF50;
}

.sub-title{
    text-align:center;
    font-size:18px;
    color:gray;
}

</style>
""",
unsafe_allow_html=True)

st.markdown("""
<div class='main-title'>
🧠 Emotion Classification Studio
</div>
""",
unsafe_allow_html=True)

st.markdown("""
<div class='sub-title'>
LSTM vs Bidirectional LSTM for Emotion Detection
</div>
""",
unsafe_allow_html=True)

st.markdown("---")

page = st.sidebar.radio(

    "Navigation",

    [
        "LSTM",
        "Bi-LSTM",
        "Comparison"
    ]

)

if page == "LSTM":

    from pages.lstm_page import show

elif page == "Bi-LSTM":

    from pages.bilstm_page import show

else:

    from pages.comparison_page import show

show()