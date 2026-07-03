"""
predictor.py
-------------
Real-time prediction pipeline. Loads both trained models from disk and
exposes a clean `predict()` function that returns a structured result
dict — used by both the Streamlit dashboard and the FastAPI endpoint.

Risk levels:
    LOW     risk_score < 0.30  — normal transaction, no action needed
    MEDIUM  0.30 <= risk_score < 0.65  — worth reviewing
    HIGH    risk_score >= 0.65  — likely fraud, block / alert recommended
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np

from src.data_generator import FEATURE_COLUMNS, MERCHANT_CATEGORIES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Module-level model cache so we don't reload from disk on every request
_rf_model = None
_iso_model = None


def _load_models():
    """Load models into module cache. Call once at startup."""
    global _rf_model, _iso_model
    if _rf_model is None:
        _rf_model = joblib.load(MODELS_DIR / "rf_classifier.joblib")
    if _iso_model is None:
        _iso_model = joblib.load(MODELS_DIR / "iso_forest.joblib")


def predict(transaction: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict whether a transaction is fraudulent.

    Args:
        transaction: Dict with keys matching FEATURE_COLUMNS:
            amount              (float)  Transaction amount in USD
            hour_of_day         (int)    0-23
            day_of_week         (int)    0=Monday, 6=Sunday
            merchant_category   (int)    0-6 (see MERCHANT_CATEGORIES)
            transactions_last_24h (int)  Count of transactions in last 24h
            amount_vs_avg_ratio (float)  Amount / user's 30-day average
            is_international    (int)    1 if foreign merchant, else 0
            account_age_days    (int)    Days since account was opened

    Returns:
        {
            "is_fraud": bool,
            "risk_score": float (0.0 - 1.0),
            "risk_level": str ("LOW" | "MEDIUM" | "HIGH"),
            "confidence": float (0.0 - 1.0),
            "anomaly_score": float (raw IsolationForest output),
            "risk_factors": list[str],
            "merchant_name": str,
            "recommendation": str,
        }
    """
    _load_models()

    # Build feature vector in the exact order used during training
    features = np.array([[transaction[col] for col in FEATURE_COLUMNS]], dtype=float)

    # Layer 1: anomaly score
    anomaly_score = float(-_iso_model.score_samples(features)[0])

    # Layer 2: classification with anomaly score appended
    features_aug = np.column_stack([features, [[anomaly_score]]])
    risk_score    = float(_rf_model.predict_proba(features_aug)[0][1])
    is_fraud      = bool(_rf_model.predict(features_aug)[0] == 1)

    risk_level    = _risk_level(risk_score)
    risk_factors  = _explain_risk(transaction, anomaly_score)
    recommendation = _recommendation(risk_level)

    return {
        "is_fraud": is_fraud,
        "risk_score": round(risk_score, 4),
        "risk_level": risk_level,
        "confidence": round(max(risk_score, 1 - risk_score), 4),
        "anomaly_score": round(anomaly_score, 4),
        "risk_factors": risk_factors,
        "merchant_name": MERCHANT_CATEGORIES.get(int(transaction["merchant_category"]), "Unknown"),
        "recommendation": recommendation,
    }


def predict_batch(transactions: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Run predict() on a list of transaction dicts."""
    return [predict(t) for t in transactions]


# ---- Helper functions --------------------------------------------------------

def _risk_level(score: float) -> str:
    if score >= 0.65:
        return "HIGH"
    if score >= 0.30:
        return "MEDIUM"
    return "LOW"


def _recommendation(risk_level: str) -> str:
    return {
        "HIGH": "🚨 Block transaction and notify cardholder immediately.",
        "MEDIUM": "⚠️  Flag for manual review before processing.",
        "LOW": "✅ Transaction appears legitimate. Approve.",
    }[risk_level]


def _explain_risk(t: Dict[str, Any], anomaly_score: float) -> list[str]:
    """Return plain-English reasons why this transaction looks risky."""
    factors = []

    if t.get("amount", 0) > 1500:
        factors.append(f"Unusually high amount (${t['amount']:,.2f})")

    if t.get("hour_of_day", 12) < 5:
        factors.append(f"Transaction at {t['hour_of_day']}:00 AM (outside normal hours)")

    if t.get("transactions_last_24h", 0) > 10:
        factors.append(f"High transaction frequency ({t['transactions_last_24h']} in last 24h)")

    if t.get("amount_vs_avg_ratio", 1.0) > 5:
        factors.append(f"Amount is {t['amount_vs_avg_ratio']:.1f}x above user's average")

    if t.get("is_international", 0) == 1 and t.get("amount", 0) > 500:
        factors.append("International transaction with high amount")

    if t.get("account_age_days", 365) < 15:
        factors.append(f"Very new account ({t['account_age_days']} days old)")

    if anomaly_score > 0.20:
        factors.append("Statistical anomaly vs. normal transaction patterns")

    if not factors:
        factors.append("No major risk signals detected")

    return factors
