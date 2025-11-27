#!/usr/bin/env python3
"""
Flask prediction API.

POST /predict
Content-Type: application/json
Body: { "features": { "tenure": 5, "MonthlyCharges": 70.0, ... } }

Response: {"churn_prob": 0.23, "churn_label": false}
"""
import json
import os
from typing import Dict

from flask import Flask, jsonify, request
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.environ.get("MODEL_PATH", "models/churn_model_v1.pkl")

app = Flask(__name__)
model = None


def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}")
    return joblib.load(path)


@app.before_first_request
def _load():
    global model
    try:
        model = load_model(MODEL_PATH)
        app.logger.info(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        app.logger.error(f"Failed to load model: {e}")
        model = None


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    global model
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    payload = request.get_json(force=True)
    if not payload:
        return jsonify({"error": "No JSON payload received"}), 400

    features = payload.get("features")
    if features is None:
        return jsonify({"error": "Expected top-level 'features' key"}), 400

    # Convert to DataFrame with single row
    df = pd.DataFrame([features])
    try:
        proba = model.predict_proba(df)[:, 1][0]
        label = bool(model.predict(df)[0])
    except Exception as e:
        return jsonify({"error": f"Model prediction failed: {e}"}), 500

    return jsonify({"churn_prob": float(proba), "churn_label": label})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
