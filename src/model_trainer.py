"""
model_trainer.py
-----------------
Trains a two-layer ensemble fraud detection model and saves it to disk.

Architecture:
    1. IsolationForest  — unsupervised anomaly scorer. Learns the "shape"
       of normal transactions without needing labels. Gives an anomaly score
       that becomes an extra feature for the next layer.

    2. RandomForestClassifier — supervised classifier trained on the labeled
       dataset. Receives the original features PLUS the IsolationForest
       anomaly score as an additional signal. This combination consistently
       outperforms either model alone on imbalanced fraud datasets.

    3. Class weighting: `class_weight="balanced"` automatically handles the
       2% fraud rate imbalance without requiring SMOTE or oversampling, which
       keeps the pipeline simpler and more explainable in interviews.

Saved artifacts (in models/ directory):
    - rf_classifier.joblib    — the RandomForest model
    - iso_forest.joblib       — the IsolationForest model
    - model_metadata.json     — evaluation metrics and feature names
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data_generator import FEATURE_COLUMNS, TARGET_COLUMN, generate_dataset

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def train(n_samples: int = 12000, random_state: int = 42, verbose: bool = True) -> dict:
    """
    Full training pipeline. Generates data, trains models, saves artifacts.

    Args:
        n_samples:    Number of synthetic transactions to train on.
        random_state: Seed for reproducibility.
        verbose:      Print progress and metrics to stdout.

    Returns:
        dict of evaluation metrics.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()

    if verbose:
        print("=" * 60)
        print("  FRAUD DETECTION MODEL — TRAINING PIPELINE")
        print("=" * 60)
        print(f"\n[1/5] Generating {n_samples:,} synthetic transactions...")

    df = generate_dataset(n_samples=n_samples, random_state=random_state)
    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    fraud_count = y.sum()
    if verbose:
        print(f"      Total: {len(df):,}  |  Fraud: {int(fraud_count)} ({fraud_count/len(y)*100:.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    # -------------------------------------------------------------------
    # LAYER 1: IsolationForest — trained on NORMAL transactions only
    # -------------------------------------------------------------------
    if verbose:
        print("\n[2/5] Training IsolationForest anomaly detector...")

    iso = IsolationForest(
        n_estimators=150,
        contamination=0.02,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_train[y_train == 0])  # fit only on normal transactions
    joblib.dump(iso, MODELS_DIR / "iso_forest.joblib")

    # IsolationForest scores: negative = more anomalous. Negate so higher = more suspicious.
    iso_train_scores = -iso.score_samples(X_train)
    iso_test_scores  = -iso.score_samples(X_test)

    # -------------------------------------------------------------------
    # LAYER 2: RandomForest — trained on all labeled data
    # -------------------------------------------------------------------
    if verbose:
        print("[3/5] Training RandomForest classifier...")

    X_train_aug = np.column_stack([X_train, iso_train_scores])
    X_test_aug  = np.column_stack([X_test,  iso_test_scores])

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train_aug, y_train)
    joblib.dump(rf, MODELS_DIR / "rf_classifier.joblib")

    # -------------------------------------------------------------------
    # EVALUATION
    # -------------------------------------------------------------------
    if verbose:
        print("[4/5] Evaluating on held-out test set...")

    y_pred  = rf.predict(X_test_aug)
    y_proba = rf.predict_proba(X_test_aug)[:, 1]

    metrics = {
        "accuracy": round(float((y_pred == y_test).mean()), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "feature_columns": FEATURE_COLUMNS,
        "n_training_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "fraud_rate_train": round(float(y_train.mean()), 4),
        "training_time_seconds": round(time.time() - start, 2),
    }

    # Save metadata
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metrics, f, indent=2)

    if verbose:
        print("\n" + "=" * 60)
        print("  MODEL PERFORMANCE ON TEST SET")
        print("=" * 60)
        print(f"  Accuracy  : {metrics['accuracy']:.1%}")
        print(f"  Precision : {metrics['precision']:.1%}")
        print(f"  Recall    : {metrics['recall']:.1%}")
        print(f"  F1 Score  : {metrics['f1_score']:.1%}")
        print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
        print(f"\n  Confusion Matrix:")
        cm = np.array(metrics["confusion_matrix"])
        print(f"    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
        print(f"    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")
        print(f"\n  Training time: {metrics['training_time_seconds']}s")
        print("=" * 60)
        print(f"\n  Models saved to: {MODELS_DIR}/")
        print("[5/5] Done.\n")

    return metrics


def models_exist() -> bool:
    """Check whether trained model files are already saved on disk."""
    return (
        (MODELS_DIR / "rf_classifier.joblib").exists()
        and (MODELS_DIR / "iso_forest.joblib").exists()
    )


def load_metadata() -> dict:
    """Load the saved evaluation metrics from the last training run."""
    meta_path = MODELS_DIR / "model_metadata.json"
    if not meta_path.exists():
        return {}
    with open(meta_path) as f:
        return json.load(f)


if __name__ == "__main__":
    train(verbose=True)
