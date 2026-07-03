"""
api/main.py
------------
FastAPI REST API for the Real-Time Fraud Detection System.

Endpoints:
    GET  /              — API welcome message
    GET  /health        — Health check (model loaded status)
    GET  /model-info    — Model metrics from last training run
    POST /predict       — Predict fraud for a single transaction
    POST /batch-predict — Predict fraud for up to 100 transactions

Run with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Then test with:
    curl -X POST http://localhost:8000/predict \
         -H "Content-Type: application/json" \
         -d '{"amount": 4500, "hour_of_day": 3, "day_of_week": 2,
              "merchant_category": 6, "transactions_last_24h": 12,
              "amount_vs_avg_ratio": 9.5, "is_international": 1,
              "account_age_days": 5}'
"""

from __future__ import annotations

from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

import sys
import os

# Make sure the project root is on the path so src.* imports work
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.predictor import predict, predict_batch
from src.model_trainer import models_exist, load_metadata, train

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Real-Time Fraud Detection API",
    description=(
        "ML-powered REST API for detecting fraudulent transactions in real time. "
        "Uses a Random Forest + Isolation Forest ensemble model."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class TransactionRequest(BaseModel):
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    hour_of_day: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6, description="0=Monday, 6=Sunday")
    merchant_category: int = Field(
        ..., ge=0, le=6,
        description="0=Grocery, 1=Electronics, 2=Restaurant, 3=Gas, 4=Travel, 5=Online, 6=Foreign"
    )
    transactions_last_24h: int = Field(..., ge=1, le=100)
    amount_vs_avg_ratio: float = Field(..., gt=0)
    is_international: int = Field(..., ge=0, le=1)
    account_age_days: int = Field(..., ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "amount": 4500.00,
                "hour_of_day": 3,
                "day_of_week": 2,
                "merchant_category": 6,
                "transactions_last_24h": 12,
                "amount_vs_avg_ratio": 9.5,
                "is_international": 1,
                "account_age_days": 5,
            }
        }


class PredictionResponse(BaseModel):
    is_fraud: bool
    risk_score: float
    risk_level: str
    confidence: float
    anomaly_score: float
    risk_factors: List[str]
    merchant_name: str
    recommendation: str


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest] = Field(..., max_length=100)


# ---------------------------------------------------------------------------
# Startup: ensure model is trained
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    if not models_exist():
        print("[startup] No trained model found. Training now...")
        train(verbose=True)
    else:
        print("[startup] Trained model loaded successfully.")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["General"])
def root():
    return {
        "name": "Real-Time Fraud Detection API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["General"])
def health():
    return {
        "status": "healthy" if models_exist() else "model_not_found",
        "model_ready": models_exist(),
    }


@app.get("/model-info", tags=["Model"])
def model_info():
    meta = load_metadata()
    if not meta:
        raise HTTPException(status_code=404, detail="Model metadata not found. Train the model first.")
    return meta


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_transaction(req: TransactionRequest):
    """
    Predict whether a single transaction is fraudulent.
    Returns a risk score (0.0–1.0), risk level, and human-readable factors.
    """
    if not models_exist():
        raise HTTPException(status_code=503, detail="Model not trained yet. POST /train to train.")
    result = predict(req.model_dump())
    return result


@app.post("/batch-predict", tags=["Prediction"])
def batch_predict(req: BatchRequest):
    """
    Predict fraud for a batch of up to 100 transactions.
    """
    if not models_exist():
        raise HTTPException(status_code=503, detail="Model not trained. POST /train to train.")
    results = predict_batch([t.model_dump() for t in req.transactions])
    total = len(results)
    flagged = sum(1 for r in results if r["is_fraud"])
    return {
        "total_transactions": total,
        "flagged_as_fraud": flagged,
        "fraud_rate": round(flagged / total, 4) if total else 0,
        "results": results,
    }


@app.post("/train", tags=["Model"])
def retrain_model():
    """Trigger a fresh model training run (takes ~10-20 seconds)."""
    metrics = train(verbose=False)
    return {"status": "trained", "metrics": metrics}
