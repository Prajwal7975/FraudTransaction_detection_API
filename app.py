from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# =========================
# LOAD BOTH MODELS
# =========================
lite_bundle = joblib.load("models/fraud_model_lite.pkl")
full_bundle = joblib.load("models/fraud_model_full.pkl")

# LITE
lite_model = lite_bundle["model"]
lite_threshold = 0.4
lite_features = lite_bundle["features"]

# FULL
full_model = full_bundle["model"]
full_threshold = 0.4
full_features = full_bundle["features"]

# Shared
risk_map = lite_bundle["risk_map"]
HIGH_AMOUNT_THRESHOLD = lite_bundle["HIGH_AMOUNT_THRESHOLD"]

type_mapping = lite_bundle.get("type_mapping", {
    "PAYMENT": 0,
    "TRANSFER": 1,
    "CASH_OUT": 2,
    "DEBIT": 3,
    "CASH_IN": 4
})

# =========================
# LITE PREPROCESS
# =========================
def preprocess_lite(data):
    df = pd.DataFrame([data])

    df["type_str"] = df["type"].astype(str).str.strip().str.upper()
    df["type_encoded"] = df["type_str"].map(type_mapping).fillna(-1)
    df["type_risk"] = df["type_str"].map(risk_map).fillna(0.5)

    if "amount" not in data or "oldbalanceOrg" not in data:
        raise ValueError("Missing required fields")

    df["newbalanceOrig"] = df["oldbalanceOrg"] - df["amount"]

    df["is_drain"] = (
        (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] <= 0)
    ).astype(int)

    df["is_full_amount"] = (df["amount"] == df["oldbalanceOrg"]).astype(int)

    df["amount_to_orig"] = df["amount"] / (df["oldbalanceOrg"] + 1e-6)
    df["balance_ratio"] = df["oldbalanceOrg"] / (df["amount"] + 1e-6)

    df["amount_log"] = np.log1p(df["amount"])

    df["is_high_amount"] = (df["amount"] > HIGH_AMOUNT_THRESHOLD).astype(int)

    df["is_transfer"] = (df["type_str"] == "TRANSFER").astype(int)
    df["is_cashout"] = (df["type_str"] == "CASH_OUT").astype(int)

    # Strong features
    df["is_suspicious_type"] = (
        df["type_str"].isin(["TRANSFER", "CASH_OUT"])
    ).astype(int)

    df["amount_flag"] = (df["amount"] > 200000).astype(int)

    df["drain_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1e-6)
    df["is_drain_full"] = (df["drain_ratio"] > 0.95).astype(int)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)

    return df[lite_features]


# =========================
# FULL PREPROCESS
# =========================
def preprocess_full(data):
    df = pd.DataFrame([data])

    required = [
        "type", "amount", "oldbalanceOrg",
        "newbalanceOrig", "oldbalanceDest", "newbalanceDest"
    ]
    for col in required:
        if col not in data:
            raise ValueError(f"Missing field: {col}")

    df["type_str"] = df["type"].astype(str).str.strip().str.upper()

    df["type_encoded"] = df["type_str"].map(type_mapping).fillna(-1)
    df["type_risk"] = df["type_str"].map(risk_map).fillna(0.5)

    df["orig_error"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["dest_error"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

    df["is_drain"] = (
        (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
    ).astype(int)

    df["is_full_amount"] = (df["amount"] == df["oldbalanceOrg"]).astype(int)

    df["amount_to_orig"] = df["amount"] / (df["oldbalanceOrg"] + 1e-6)
    df["amount_to_dest"] = df["amount"] / (df["oldbalanceDest"] + 1e-6)

    df["balance_ratio"] = df["oldbalanceOrg"] / (df["amount"] + 1e-6)
    df["amount_log"] = np.log1p(df["amount"])

    df["is_high_amount"] = (df["amount"] > HIGH_AMOUNT_THRESHOLD).astype(int)

    df["is_transfer"] = (df["type_str"] == "TRANSFER").astype(int)
    df["is_cashout"] = (df["type_str"] == "CASH_OUT").astype(int)

    # Strong features
    df["is_suspicious_type"] = (
        df["type_str"].isin(["TRANSFER", "CASH_OUT"])
    ).astype(int)

    df["amount_flag"] = (df["amount"] > 200000).astype(int)

    df["drain_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1e-6)
    df["is_drain_full"] = (df["drain_ratio"] > 0.95).astype(int)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)

    return df[full_features]


# =========================
# LITE API (ANDROID)
# =========================
@app.route("/predict", methods=["POST"])
def predict_lite():
    try:
        data = request.get_json()
        df = preprocess_lite(data)

        if hasattr(lite_model, "feature_names_in_"):
            df = df[lite_model.feature_names_in_]

        prob = float(lite_model.predict_proba(df)[0][1])
        pred = int(prob >= lite_threshold)

        return jsonify(format_response(prob, pred))

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# =========================
# FULL API (BANK)
# =========================
@app.route("/predict_full", methods=["POST"])
def predict_full():
    try:
        data = request.get_json()
        df = preprocess_full(data)

        if hasattr(full_model, "feature_names_in_"):
            df = df[full_model.feature_names_in_]

        prob = float(full_model.predict_proba(df)[0][1])
        pred = int(prob >= full_threshold)

        return jsonify(format_response(prob, pred))

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# =========================
# RESPONSE FORMAT
# =========================
def format_response(prob, pred):
    if prob > 0.7:
        risk = "HIGH"
    elif prob > 0.4:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "fraud_probability": round(prob, 4),
        "prediction": "FRAUD" if pred else "LEGIT",
        "risk_level": risk
    }


# =========================
# HEALTH CHECK
# =========================
@app.route("/")
def home():
    return "Fraud Detection API (Lite + Full) Running 🚀"


# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)