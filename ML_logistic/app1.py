from flask import Flask, request, jsonify
import pickle
import re

# Load pipeline
with open("pipe.pkl", "rb") as f:
    pipe = pickle.load(f)

# Initialize Flask app
app = Flask(__name__)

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
@app.route("/app1", methods=["GET"])
def home():
    return jsonify({"message": "logistic Sentiment Flask API with Cleaner is running!"})

# Prediction endpoint
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400
    
    # Clean text
    cleaned = clean_text(data["text"])
    
    # Predict
    prediction = pipe.predict([cleaned])[0]
    
    # Probabilities if available
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba([cleaned])[0].tolist()
        return jsonify({"cleaned_text": cleaned, "prediction": prediction, "probabilities": proba})
    
    return jsonify({"cleaned_text": cleaned, "prediction": prediction})

if __name__ == "__main__":
    app.run(debug=True,port=8000)