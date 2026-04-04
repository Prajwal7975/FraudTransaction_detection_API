from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

EPS = 1e-6

# =============================================================================
# LOAD MODELS
# =============================================================================
lite_bundle = joblib.load("models/fraud_model_lite.pkl")
full_bundle = joblib.load("models/fraud_model_full.pkl")

lite_model     = lite_bundle["model"]
lite_threshold = lite_bundle["threshold"]   # tuned per-model from precision-recall curve
lite_features  = lite_bundle["features"]

full_model     = full_bundle["model"]
full_threshold = full_bundle["threshold"]   # tuned per-model from precision-recall curve
full_features  = full_bundle["features"]

risk_map              = lite_bundle["risk_map"]
HIGH_AMOUNT_THRESHOLD = lite_bundle["HIGH_AMOUNT_THRESHOLD"]

type_mapping = lite_bundle.get("type_mapping", {
    "PAYMENT":  0,
    "TRANSFER": 1,
    "CASH_OUT": 2,
    "DEBIT":    3,
    "CASH_IN":  4
})

VALID_TYPES = set(type_mapping.keys())


# =============================================================================
# HELPERS
# =============================================================================
def validate_numeric(data, field, min_val=0):
    """Raises ValueError if field is missing, non-numeric, or below min_val."""
    if field not in data:
        raise ValueError(f"Missing required field: '{field}'")
    try:
        val = float(data[field])
    except (TypeError, ValueError):
        raise ValueError(f"Field '{field}' must be a number, got: {data[field]!r}")
    if val < min_val:
        raise ValueError(f"Field '{field}' must be >= {min_val}, got: {val}")
    return val


def validate_type(data):
    """Raises ValueError if 'type' is missing or not a recognised transaction type."""
    if "type" not in data:
        raise ValueError("Missing required field: 'type'")
    t = str(data["type"]).strip().upper()
    if t not in VALID_TYPES:
        raise ValueError(
            f"Unknown transaction type: '{data['type']}'. "
            f"Valid values: {sorted(VALID_TYPES)}"
        )
    return t


def build_response(prob, pred, mode, threshold):
    """
    Build the JSON payload returned to the Flutter app.

    risk_level is computed relative to the model's own threshold, not against
    fixed constants (0.4 / 0.7), because fraud probabilities from this model
    are intentionally low (0.02–0.20 range) due to extreme class imbalance.

    risk_ratio = prob / threshold
        >= 3  → HIGH   (strongly above threshold)
         >= 1  → MEDIUM (above threshold, predicted fraud)
         < 1   → LOW    (below threshold, predicted legit)
    """
    risk_ratio = prob / (threshold + EPS)

    if pred == 1 and risk_ratio >= 3:
        risk = "HIGH"
    elif pred == 1:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        # --- Primary fields (Flutter decision logic) ---
        "is_fraud":         bool(pred),
        "prediction":       "FRAUD" if pred else "LEGIT",
        "risk_level":       risk,                        # "HIGH" | "MEDIUM" | "LOW"

        # --- Probability fields (UI bars / animations) ---
        "fraud_probability": round(prob, 6),             # raw 0.0–1.0
        "fraud_score_pct":  round(prob * 100, 2),        # 0–100 for progress bars

        # --- Threshold context (debug / info screens) ---
        "threshold_used":   round(threshold, 6),
        "risk_ratio":       round(risk_ratio, 2),        # how many × above threshold

        # --- Model metadata ---
        "model_used":       mode.upper(),                # "LITE" | "FULL"
    }


# =============================================================================
# LITE PREPROCESSING  (customer / Flutter app)
# Inputs:  type, amount, oldbalanceOrg
# =============================================================================
def preprocess_lite(data):
    # --- Validate ---
    tx_type = validate_type(data)
    amount  = validate_numeric(data, "amount",        min_val=0)
    old_bal = validate_numeric(data, "oldbalanceOrg", min_val=0)

    df = pd.DataFrame([{
        "type":          tx_type,
        "amount":        amount,
        "oldbalanceOrg": old_bal,
    }])

    # --- Type encoding ---
    df["type_str"]     = df["type"].astype(str).str.strip().str.upper()
    df["type_encoded"] = df["type_str"].map(type_mapping).fillna(-1)
    df["type_risk"]    = df["type_str"].map(risk_map).fillna(0.5)

    # --- Drain signals ---
    # Drain computed from oldbalanceOrg + amount only (no newbalanceOrig needed)
    df["is_drain"]       = (
        (df["oldbalanceOrg"] > 0) & (df["oldbalanceOrg"] - df["amount"] <= 0)
    ).astype(int)
    df["drain_ratio"]    = df["amount"] / (df["oldbalanceOrg"] + EPS)
    df["is_drain_full"]  = (df["drain_ratio"] > 0.95).astype(int)
    df["is_full_amount"] = (df["amount"] == df["oldbalanceOrg"]).astype(int)
    df["amount_gt_balance"] = (df["amount"] > df["oldbalanceOrg"]).astype(int)

    # --- Amount features ---
    df["amount_log"]     = np.log1p(df["amount"])
    df["is_high_amount"] = (df["amount"] > HIGH_AMOUNT_THRESHOLD).astype(int)
    df["amount_flag"]    = (df["amount"] > 200000).astype(int)
    df["amount_to_orig"] = df["amount"] / (df["oldbalanceOrg"] + EPS)
    df["balance_ratio"]  = df["oldbalanceOrg"] / (df["amount"] + EPS)

    # --- Type flags ---
    df["is_transfer"]        = (df["type_str"] == "TRANSFER").astype(int)
    df["is_cashout"]         = (df["type_str"] == "CASH_OUT").astype(int)
    df["is_suspicious_type"] = (df["is_transfer"] | df["is_cashout"])

    # --- Composite signals (must match training exactly) ---
    df["drain_and_suspicious_type"] = (
        df["is_drain_full"] & df["is_suspicious_type"]
    ).astype(int)
    df["drain_and_transfer"] = (df["is_drain_full"] & df["is_transfer"]).astype(int)
    df["drain_and_cashout"]  = (df["is_drain_full"] & df["is_cashout"]).astype(int)
    df["high_amount_suspicious"] = (
        df["amount_flag"] & df["is_suspicious_type"]
    ).astype(int)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)

    return df[lite_features]


# =============================================================================
# FULL PREPROCESSING  (bank backend)
# Inputs:  type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest
# =============================================================================
def preprocess_full(data):
    # --- Validate ---
    tx_type  = validate_type(data)
    amount   = validate_numeric(data, "amount",        min_val=0)
    old_orig = validate_numeric(data, "oldbalanceOrg", min_val=0)
    new_orig = validate_numeric(data, "newbalanceOrig", min_val=0)
    old_dest = validate_numeric(data, "oldbalanceDest", min_val=0)
    new_dest = validate_numeric(data, "newbalanceDest", min_val=0)

    df = pd.DataFrame([{
        "type":           tx_type,
        "amount":         amount,
        "oldbalanceOrg":  old_orig,
        "newbalanceOrig": new_orig,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
    }])

    # --- Type encoding ---
    df["type_str"]     = df["type"].astype(str).str.strip().str.upper()
    df["type_encoded"] = df["type_str"].map(type_mapping).fillna(-1)
    df["type_risk"]    = df["type_str"].map(risk_map).fillna(0.5)

    # --- Balance error signals (most discriminative for bank model) ---
    df["orig_error"]      = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["dest_error"]      = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["orig_error_abs"]  = df["orig_error"].abs()
    df["dest_error_abs"]  = df["dest_error"].abs()
    df["orig_error_log"]  = np.log1p(df["orig_error_abs"])
    df["dest_error_log"]  = np.log1p(df["dest_error_abs"])
    df["total_error_log"] = np.log1p(df["orig_error_abs"] + df["dest_error_abs"])
    df["both_errors_nonzero"] = (
        (df["orig_error_abs"] > 0.01) & (df["dest_error_abs"] > 0.01)
    ).astype(int)

    # --- Drain signals ---
    df["is_drain"]       = (
        (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
    ).astype(int)
    df["drain_ratio"]    = df["amount"] / (df["oldbalanceOrg"] + EPS)
    df["is_drain_full"]  = (df["drain_ratio"] > 0.95).astype(int)
    df["is_full_amount"] = (df["amount"] == df["oldbalanceOrg"]).astype(int)

    # --- Amount features ---
    df["amount_log"]     = np.log1p(df["amount"])
    df["is_high_amount"] = (df["amount"] > HIGH_AMOUNT_THRESHOLD).astype(int)
    df["amount_flag"]    = (df["amount"] > 200000).astype(int)
    df["amount_to_orig"] = df["amount"] / (df["oldbalanceOrg"] + EPS)
    df["amount_to_dest"] = df["amount"] / (df["oldbalanceDest"] + EPS)
    df["balance_ratio"]  = df["oldbalanceOrg"] / (df["amount"] + EPS)

    # --- Destination / mule signals ---
    df["dest_was_zero"]    = (df["oldbalanceDest"] == 0).astype(int)
    df["dest_no_increase"] = (
        (df["amount"] > 0) & (df["newbalanceDest"] <= df["oldbalanceDest"])
    ).astype(int)

    # --- Type flags ---
    df["is_transfer"]        = (df["type_str"] == "TRANSFER").astype(int)
    df["is_cashout"]         = (df["type_str"] == "CASH_OUT").astype(int)
    df["is_suspicious_type"] = (df["is_transfer"] | df["is_cashout"])

    # --- Composite signals (must match training exactly) ---
    df["drain_and_suspicious_type"] = (
        df["is_drain_full"] & df["is_suspicious_type"]
    ).astype(int)
    df["mule_transfer"] = (
        df["dest_was_zero"] & df["is_transfer"]
    ).astype(int)
    df["error_and_suspicious_type"] = (
        df["both_errors_nonzero"] & df["is_suspicious_type"]
    ).astype(int)
    df["drain_error_combo"] = (
        df["is_drain"].astype(bool) & (df["orig_error_abs"] > 0.01)
    ).astype(int)
    df["fraud_fingerprint"] = (
        df["is_drain"].astype(bool)
        & df["both_errors_nonzero"].astype(bool)
        & df["is_suspicious_type"].astype(bool)
    ).astype(int)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)

    return df[full_features]


# =============================================================================
# ROUTE: /predict   — LITE model  (Flutter / customer app)
#
# POST body (JSON):
# {
#   "type":          "TRANSFER",   // PAYMENT | TRANSFER | CASH_OUT | DEBIT | CASH_IN
#   "amount":        500000.0,     // transaction amount  (>= 0)
#   "oldbalanceOrg": 500000.0      // sender balance before transaction (>= 0)
# }
#
# Response:
# {
#   "is_fraud":          true,
#   "prediction":        "FRAUD",       // "FRAUD" | "LEGIT"
#   "risk_level":        "HIGH",        // "HIGH" | "MEDIUM" | "LOW"
#   "fraud_probability": 0.183472,      // raw model probability (0.0–1.0)
#   "fraud_score_pct":   18.35,         // same as percentage (for progress bars)
#   "threshold_used":    0.042300,      // decision boundary used
#   "risk_ratio":        4.34,          // fraud_probability / threshold
#   "model_used":        "LITE"
# }
# =============================================================================
@app.route("/predict", methods=["POST"])
def predict_lite():
    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        df = preprocess_lite(data)

        if hasattr(lite_model, "feature_names_in_"):
            df = df[lite_model.feature_names_in_]

        prob = float(lite_model.predict_proba(df)[0][1])
        pred = int(prob >= lite_threshold)

        return jsonify(build_response(prob, pred, mode="lite", threshold=lite_threshold))

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# =============================================================================
# ROUTE: /predict_full  — FULL model  (bank backend)
#
# POST body (JSON):
# {
#   "type":           "TRANSFER",
#   "amount":         500000.0,
#   "oldbalanceOrg":  500000.0,
#   "newbalanceOrig": 0.0,          // sender balance AFTER transaction
#   "oldbalanceDest": 0.0,          // receiver balance BEFORE transaction
#   "newbalanceDest": 500000.0      // receiver balance AFTER transaction
# }
#
# Response: same shape as /predict, with "model_used": "FULL"
# =============================================================================
@app.route("/predict_full", methods=["POST"])
def predict_full():
    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        df = preprocess_full(data)

        if hasattr(full_model, "feature_names_in_"):
            df = df[full_model.feature_names_in_]

        prob = float(full_model.predict_proba(df)[0][1])
        pred = int(prob >= full_threshold)

        return jsonify(build_response(prob, pred, mode="full", threshold=full_threshold))

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# =============================================================================
# HEALTH CHECK
# =============================================================================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":          "ok",
        "lite_threshold":  round(lite_threshold, 6),
        "full_threshold":  round(full_threshold, 6),
        "lite_features":   len(lite_features),
        "full_features":   len(full_features),
        "valid_types":     sorted(VALID_TYPES),
    })


@app.route("/")
def home():
    return jsonify({
        "service":   "Fraud Detection API",
        "endpoints": {
            "POST /predict":      "LITE model — requires: type, amount, oldbalanceOrg",
            "POST /predict_full": "FULL model — requires: type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest",
            "GET  /health":       "Model info and thresholds",
        }
    })


# =============================================================================
# RUN
# =============================================================================
if __name__ == "__main__":
    app.run(debug=True)