"""
data_generator.py
------------------
Generates a realistic synthetic transaction dataset for training and testing
the fraud detection model. The fraud patterns injected here mirror real-world
patterns studied in financial crime research:

  - Unusual transaction timing (2-5 AM)
  - Unusually high amounts relative to the user's own average
  - International / foreign merchant transactions with high amounts
  - Rapid repeated transactions within a short time window
  - New accounts making large first purchases

The dataset is kept at ~2% fraud rate, which matches real-world card fraud
base rates and forces the model to learn on imbalanced data — a real-world
engineering challenge that interviewers appreciate seeing addressed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import random
import string
from pathlib import Path


MERCHANT_CATEGORIES = {
    0: "Grocery",
    1: "Electronics",
    2: "Restaurant",
    3: "Gas Station",
    4: "Travel",
    5: "Online Shopping",
    6: "Foreign / International",
}

FRAUD_RATE = 0.02  # 2% fraud — realistic for credit card datasets


def _random_transaction_id(n: int = 8) -> str:
    return "TXN-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


def generate_dataset(n_samples: int = 12000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a labeled transaction dataset.

    Returns:
        DataFrame with columns:
            transaction_id, user_id, amount, hour_of_day, day_of_week,
            merchant_category, merchant_category_name, transactions_last_24h,
            amount_vs_avg_ratio, is_international, account_age_days, is_fraud
    """
    rng = np.random.default_rng(random_state)
    random.seed(random_state)

    n_fraud = int(n_samples * FRAUD_RATE)
    n_normal = n_samples - n_fraud

    # ---------------------------------------------------------------
    # NORMAL TRANSACTIONS
    # ---------------------------------------------------------------
    normal = {
        "amount": rng.lognormal(mean=4.5, sigma=1.0, size=n_normal).clip(1, 1200),
        "hour_of_day": rng.integers(7, 22, size=n_normal),          # business hours
        "day_of_week": rng.integers(0, 7, size=n_normal),
        "merchant_category": rng.integers(0, 6, size=n_normal),     # no foreign (6)
        "transactions_last_24h": rng.integers(1, 5, size=n_normal),
        "amount_vs_avg_ratio": rng.normal(1.0, 0.3, size=n_normal).clip(0.1, 3.0),
        "is_international": rng.integers(0, 2, size=n_normal, endpoint=False) * 0,  # all domestic
        "account_age_days": rng.integers(30, 3650, size=n_normal),
    }
    normal_df = pd.DataFrame(normal)
    normal_df["is_fraud"] = 0

    # ---------------------------------------------------------------
    # FRAUD TRANSACTIONS
    # Four fraud archetypes, randomly blended
    # ---------------------------------------------------------------
    fraud_rows = []
    archetypes = ["late_night_high_amount", "rapid_fire", "international_high", "new_account_large"]

    for _ in range(n_fraud):
        archetype = rng.choice(archetypes)

        if archetype == "late_night_high_amount":
            row = dict(
                amount=float(rng.uniform(600, 4000)),
                hour_of_day=int(rng.integers(1, 5)),          # 1-4 AM
                day_of_week=int(rng.integers(0, 7)),
                merchant_category=int(rng.integers(1, 7)),
                transactions_last_24h=int(rng.integers(1, 4)),
                amount_vs_avg_ratio=float(rng.uniform(5, 15)),
                is_international=int(rng.integers(0, 2)),
                account_age_days=int(rng.integers(30, 3650)),
            )
        elif archetype == "rapid_fire":
            row = dict(
                amount=float(rng.uniform(50, 500)),
                hour_of_day=int(rng.integers(0, 24)),
                day_of_week=int(rng.integers(0, 7)),
                merchant_category=int(rng.integers(0, 7)),
                transactions_last_24h=int(rng.integers(12, 25)),  # high frequency
                amount_vs_avg_ratio=float(rng.uniform(0.8, 2.5)),
                is_international=int(rng.integers(0, 2)),
                account_age_days=int(rng.integers(30, 3650)),
            )
        elif archetype == "international_high":
            row = dict(
                amount=float(rng.uniform(800, 5000)),
                hour_of_day=int(rng.integers(0, 24)),
                day_of_week=int(rng.integers(0, 7)),
                merchant_category=6,                             # foreign
                transactions_last_24h=int(rng.integers(1, 6)),
                amount_vs_avg_ratio=float(rng.uniform(4, 12)),
                is_international=1,
                account_age_days=int(rng.integers(30, 3650)),
            )
        else:  # new_account_large
            row = dict(
                amount=float(rng.uniform(1000, 6000)),
                hour_of_day=int(rng.integers(9, 21)),
                day_of_week=int(rng.integers(0, 7)),
                merchant_category=int(rng.integers(1, 7)),
                transactions_last_24h=int(rng.integers(1, 4)),
                amount_vs_avg_ratio=float(rng.uniform(8, 20)),
                is_international=int(rng.integers(0, 2)),
                account_age_days=int(rng.integers(1, 30)),      # brand new account
            )
        row["is_fraud"] = 1
        fraud_rows.append(row)

    fraud_df = pd.DataFrame(fraud_rows)

    # ---------------------------------------------------------------
    # Combine & add ID columns
    # ---------------------------------------------------------------
    df = pd.concat([normal_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    df["transaction_id"] = [_random_transaction_id() for _ in range(len(df))]
    df["user_id"] = ["USR-" + str(rng.integers(1000, 9999)) for _ in range(len(df))]
    df["merchant_category_name"] = df["merchant_category"].map(MERCHANT_CATEGORIES)

    # Round amounts to 2 decimal places for realism
    df["amount"] = df["amount"].round(2)
    df["amount_vs_avg_ratio"] = df["amount_vs_avg_ratio"].round(3)

    # Column order
    columns = [
        "transaction_id", "user_id", "amount", "hour_of_day", "day_of_week",
        "merchant_category", "merchant_category_name",
        "transactions_last_24h", "amount_vs_avg_ratio",
        "is_international", "account_age_days", "is_fraud",
    ]
    return df[columns]


def save_sample_data(output_path: str | Path, n_samples: int = 200) -> None:
    """Save a small readable sample (200 rows) for portfolio demos."""
    df = generate_dataset(n_samples=n_samples)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "day_of_week",
    "merchant_category",
    "transactions_last_24h",
    "amount_vs_avg_ratio",
    "is_international",
    "account_age_days",
]

TARGET_COLUMN = "is_fraud"
