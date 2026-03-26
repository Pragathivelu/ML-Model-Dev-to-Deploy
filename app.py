from flask import Flask, request, jsonify
import pandas as pd
import pickle
import logging
logging.basicConfig(level=logging.INFO)

# ========================
# Load Model
# ========================
with open("ids_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# ========================
# Create App
# ========================
app = Flask(__name__)

# ========================
# Home Route
# ========================
@app.route("/")
def home():
    return "Intrusion Detection API is running 🚀"

# ========================
# Prediction Route
# ========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON input
        data = request.get_json()

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Predict
        prediction = model.predict(df)[0]

        # Optional: probability
        prob = model.predict_proba(df)[0][1]

        # Convert to label
        result = "Attack" if prediction == 1 else "Normal"

        return jsonify({
            "prediction": result,
            "probability": float(prob)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })

# ========================
# Run Server
# ========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)