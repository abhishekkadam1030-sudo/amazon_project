from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import re

# Load pipeline
with open("pipe.pkl", "rb") as f:
    pipe = pickle.load(f)

# FastAPI app
app = FastAPI(title="Sentiment Classification API")

# Input schema
class TextInput(BaseModel):
    text: str

# --- Text Cleaner Function ---
def clean_text(text: str) -> str:
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    # Remove mentions and hashtags
    text = re.sub(r"@\w+|#\w+", "", text)
    # Remove punctuation and digits
    text = re.sub(r"[^a-z\s]", "", text)
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Root endpoint
@app.get("/")
def home():
    return {"message": "logistic Sentiment API with Cleaner is running!"}

# Prediction endpoint
@app.post("/predict")
def predict(input: TextInput):
    # Clean the text first
    cleaned = clean_text(input.text)
    # Predict
    prediction = pipe.predict([cleaned])[0]
    # Probabilities if available
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba([cleaned])[0].tolist()
        return {"cleaned_text": cleaned, "prediction": prediction, "probabilities": proba}
    return {"cleaned_text": cleaned, "prediction": prediction}