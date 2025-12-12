import streamlit as st
import pickle as pk

# Load pipeline
with open("pipe.pkl", "rb") as f:
    pipe = pk.load(f)

# Define mapping
label_map = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

st.title("Sentiment Classifier Demo 🎯")

user_input = st.text_area("Enter text to analyze:", "")

if st.button("Predict"):
    if user_input.strip():
        # Predict
        prediction = pipe.predict([user_input])[0]
        sentiment = label_map[prediction]   # map directly here
        proba = pipe.predict_proba([user_input])[0]

        st.success(f"**Predicted Sentiment:** {sentiment}")

    else:
        st.warning("Please enter some text before predicting.")