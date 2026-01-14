from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

# -------------------------------------------------
# 1. Create Flask App
# -------------------------------------------------
app = Flask(__name__)

# -------------------------------------------------
# 2. Load Trained Model
# -------------------------------------------------
PROJECT_ROOT = "/content/diabetes_system"
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "diabetes_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
EXPECTED_FEATURES = model.coef_.shape[1]

# -------------------------------------------------
# 3. Health Check (Optional but Recommended)
# -------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Diabetes Prediction API is running",
        "endpoint": "/predict",
        "expected_features": EXPECTED_FEATURES
    })

# -------------------------------------------------
# 4. Prediction Endpoint
# -------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json()

        if payload is None:
            return jsonify({"error": "Request body must be JSON"}), 400

        if "features" not in payload:
            return jsonify({"error": "Missing 'features' key"}), 400

        features = payload["features"]

        if not isinstance(features, list):
            return jsonify({"error": "'features' must be a list"}), 400

        if len(features) != EXPECTED_FEATURES:
            return jsonify({
                "error": f"Expected {EXPECTED_FEATURES} features, got {len(features)}"
            }), 400

        X = np.array(features).reshape(1, -1)

        prediction = int(model.predict(X)[0])
        confidence = float(model.predict_proba(X)[0][1])

        return jsonify({
            "diabetes": prediction,
            "confidence": round(confidence, 3)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------------------------------
# 5. Start Flask Server
# -------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
