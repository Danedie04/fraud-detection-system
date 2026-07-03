"""
tests/test_predictor.py
------------------------
Unit tests for the fraud detection pipeline.
Run with:  pytest tests/ -v

Tests cover data generation, model training, and prediction outputs —
demonstrating production-grade testing practices that interviewers
specifically look for in a portfolio project.
"""

import sys
import os
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.data_generator import generate_dataset, FEATURE_COLUMNS, TARGET_COLUMN
from src.model_trainer import train, models_exist


# ---- Data Generator Tests ---------------------------------------------------

class TestDataGenerator:

    def test_dataset_shape(self):
        df = generate_dataset(n_samples=500)
        assert len(df) == 500
        assert len(df.columns) >= 10

    def test_feature_columns_present(self):
        df = generate_dataset(n_samples=200)
        for col in FEATURE_COLUMNS:
            assert col in df.columns, f"Missing feature column: {col}"

    def test_target_column_is_binary(self):
        df = generate_dataset(n_samples=200)
        unique_vals = set(df[TARGET_COLUMN].unique())
        assert unique_vals.issubset({0, 1}), f"Non-binary target values: {unique_vals}"

    def test_fraud_rate_is_realistic(self):
        df = generate_dataset(n_samples=2000)
        fraud_rate = df[TARGET_COLUMN].mean()
        assert 0.005 < fraud_rate < 0.10, f"Unrealistic fraud rate: {fraud_rate:.2%}"

    def test_no_null_features(self):
        df = generate_dataset(n_samples=500)
        for col in FEATURE_COLUMNS:
            assert df[col].isna().sum() == 0, f"Null values found in column: {col}"

    def test_amount_is_positive(self):
        df = generate_dataset(n_samples=500)
        assert (df["amount"] > 0).all()

    def test_hour_is_valid_range(self):
        df = generate_dataset(n_samples=500)
        assert df["hour_of_day"].between(0, 23).all()

    def test_reproducibility(self):
        df1 = generate_dataset(n_samples=100, random_state=42)
        df2 = generate_dataset(n_samples=100, random_state=42)
        assert df1["amount"].equals(df2["amount"])


# ---- Model Training Tests ---------------------------------------------------

class TestModelTrainer:

    def test_train_returns_metrics(self):
        metrics = train(n_samples=1000, verbose=False)
        for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            assert key in metrics, f"Missing metric: {key}"

    def test_accuracy_above_baseline(self):
        metrics = train(n_samples=1000, verbose=False)
        # Baseline (always predict majority class) = ~98%.
        # Model should be meaningfully better on fraud-specific metrics.
        assert metrics["roc_auc"] > 0.85, f"ROC-AUC too low: {metrics['roc_auc']}"

    def test_models_saved_to_disk(self):
        train(n_samples=1000, verbose=False)
        assert models_exist(), "Model files not found after training"

    def test_confusion_matrix_in_metadata(self):
        metrics = train(n_samples=1000, verbose=False)
        cm = metrics["confusion_matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2


# ---- Prediction Tests -------------------------------------------------------

class TestPredictor:

    @pytest.fixture(autouse=True)
    def ensure_model(self):
        if not models_exist():
            train(n_samples=1000, verbose=False)

    def _normal_txn(self):
        return {
            "amount": 75.0,
            "hour_of_day": 14,
            "day_of_week": 2,
            "merchant_category": 0,
            "transactions_last_24h": 2,
            "amount_vs_avg_ratio": 0.9,
            "is_international": 0,
            "account_age_days": 800,
        }

    def _fraud_txn(self):
        return {
            "amount": 4500.0,
            "hour_of_day": 3,
            "day_of_week": 2,
            "merchant_category": 6,
            "transactions_last_24h": 15,
            "amount_vs_avg_ratio": 12.0,
            "is_international": 1,
            "account_age_days": 3,
        }

    def test_predict_output_keys(self):
        from src.predictor import predict
        result = predict(self._normal_txn())
        for key in ["is_fraud", "risk_score", "risk_level", "risk_factors", "recommendation"]:
            assert key in result

    def test_risk_score_is_probability(self):
        from src.predictor import predict
        result = predict(self._normal_txn())
        assert 0.0 <= result["risk_score"] <= 1.0

    def test_risk_level_is_valid(self):
        from src.predictor import predict
        result = predict(self._normal_txn())
        assert result["risk_level"] in {"LOW", "MEDIUM", "HIGH"}

    def test_obvious_fraud_gets_high_risk(self):
        from src.predictor import predict
        result = predict(self._fraud_txn())
        assert result["risk_score"] > 0.5, f"Obvious fraud scored only {result['risk_score']:.4f}"

    def test_normal_transaction_gets_low_risk(self):
        from src.predictor import predict
        result = predict(self._normal_txn())
        assert result["risk_score"] < 0.5, f"Normal txn scored {result['risk_score']:.4f}"

    def test_risk_factors_is_list(self):
        from src.predictor import predict
        result = predict(self._fraud_txn())
        assert isinstance(result["risk_factors"], list)
        assert len(result["risk_factors"]) > 0

    def test_recommendation_is_nonempty(self):
        from src.predictor import predict
        result = predict(self._normal_txn())
        assert isinstance(result["recommendation"], str)
        assert len(result["recommendation"]) > 0
