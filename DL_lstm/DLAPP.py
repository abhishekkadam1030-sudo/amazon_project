import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------
# Load tokenizer and model
# -------------------------------
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

model = load_model("lstm_baseline1.h5")

# Define maxlen (must match training)
MAXLEN = 100

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("Sentiment Classification Demo (3-class)")
st.write("Enter text below and get sentiment prediction using LSTM baseline model.")

# Input text
user_input = st.text_area("Your text:", "This movie was fantastic!")

if st.button("Predict"):
    # Preprocess input
    seq = tokenizer.texts_to_sequences([user_input])
    padded = pad_sequences(seq, maxlen=MAXLEN)

    # Predict
    prediction = model.predict(padded)[0]  # shape: (3,)
    predicted_class = np.argmax(prediction)

    # Map class indices to labels
    class_labels = ["Negative 😞", "Neutral 😐", "Positive 😀"]
    sentiment = class_labels[predicted_class]

    # Display result
    st.subheader(f"Prediction: {sentiment}")
    st.write("Class probabilities:")
    for label, prob in zip(class_labels, prediction):
        st.write(f"{label}: {prob:.4f}")