# 🛡️ Real-Time Fraud Detection System

> An ML-powered transaction monitoring system that detects fraudulent activity in real time using a Random Forest + Isolation Forest ensemble — with a live Streamlit dashboard and a production-grade FastAPI backend.

**📊 Tech Stack:** Python · scikit-learn · FastAPI · Streamlit · Plotly · Pandas

---

## 📌 What This Project Does

Financial fraud costs businesses billions every year. This system automates first-line fraud detection by analyzing transaction signals in real time and assigning a **risk score (0–100)** that determines whether a transaction should be approved, reviewed, or blocked.

**Key capabilities:**

| Feature | Description |
|---|---|
| 🔴 Real-time scoring | Every transaction is scored in under 50ms |
| 📊 Live dashboard | Streamlit UI with animated transaction feed and charts |
| 🔬 Manual inspection | Enter any transaction and get a risk breakdown |
| 📦 Batch analysis | Scan 50+ transactions at once and download a CSV report |
| 🌐 REST API | FastAPI endpoint for integration with any payment system |
| 📈 Model metrics | ROC-AUC, Precision, Recall, Confusion Matrix all tracked |

---

## 🏗️ Architecture

```
fraud-detection-system/
├── app.py                        # Streamlit dashboard (main entry point)
├── api/
│   └── main.py                   # FastAPI REST API (optional backend)
├── src/
│   ├── data_generator.py         # Synthetic transaction data with fraud patterns
│   ├── model_trainer.py          # Training pipeline (RF + Isolation Forest)
│   └── predictor.py              # Real-time prediction with risk explanation
├── models/                       # Auto-created — stores trained model artifacts
├── data/
│   └── sample_transactions.csv   # 200-row labeled demo dataset
├── tests/
│   └── test_predictor.py         # Pytest test suite (15 tests)
└── requirements.txt
```

---

## 🧠 ML Model Design

### Two-Layer Ensemble

**Layer 1 — IsolationForest (unsupervised)**  
Trained only on normal transactions to learn the "shape" of legitimate activity. Produces an anomaly score for every new transaction: the further a transaction is from normal behavior, the higher its anomaly score.

**Layer 2 — RandomForestClassifier (supervised)**  
Trained on labeled data (normal + fraud) with the IsolationForest anomaly score as an additional feature. `class_weight='balanced'` handles the realistic 2% fraud imbalance.

**Why this combination outperforms a single model:**  
The Isolation Forest catches statistical outliers that don't match historical patterns (novel fraud). The Random Forest catches fraud patterns it has seen before (known fraud). Together they cover both attack vectors — the same approach used in production fraud systems at financial institutions.

### Fraud Patterns Detected

| Pattern | Signal |
|---|---|
| Late-night high-value | Amount > $1,500 between 1–4 AM |
| Rapid card testing | > 10 transactions in 24 hours |
| International + high amount | Foreign merchant, amount > $800, ratio > 4x |
| New account large purchase | Account < 15 days old, amount > $1,000 |
| Anomalous transaction | IsolationForest anomaly score > threshold |

---

## 🚀 Setup — Step by Step (Copy-Paste Ready)

### Step 1 — Clone or download the project

```bash
git clone https://github.com/<your-username>/fraud-detection-system.git
cd fraud-detection-system
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Run the Streamlit dashboard

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. On first launch it auto-trains the model (~15 seconds), then you're live. Click **"Simulate Transaction"** or **"Simulate Fraud Attempt"** to see the detector in action.

### Step 5 — (Optional) Run the FastAPI backend

Open a second terminal:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000/docs` for the interactive Swagger UI.

Test with curl:

```bash
# Test a suspicious transaction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 4500,
    "hour_of_day": 3,
    "day_of_week": 2,
    "merchant_category": 6,
    "transactions_last_24h": 14,
    "amount_vs_avg_ratio": 11.5,
    "is_international": 1,
    "account_age_days": 3
  }'
```

Expected response:

```json
{
  "is_fraud": true,
  "risk_score": 0.94,
  "risk_level": "HIGH",
  "risk_factors": [
    "Unusually high amount ($4,500.00)",
    "Transaction at 3:00 AM",
    "International transaction with high amount",
    "Very new account (3 days old)",
    "Statistical anomaly vs. normal patterns"
  ],
  "recommendation": "🚨 Block transaction and notify cardholder immediately."
}
```

### Step 6 — Deploy live on Streamlit Community Cloud (Free)

1. Push this project to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → sign in with GitHub.
3. Click **New app** → select your repo → set main file: `app.py` → Deploy.
4. Copy the live URL into this README and your resume.

### Step 7 — Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Real-time Fraud Detection System"
git branch -M main
git remote add origin https://github.com/<your-username>/fraud-detection-system.git
git push -u origin main
```

### Step 8 — Run the test suite

```bash
pytest tests/ -v
```

Expected output: **15 passed**

---

## 📊 Model Performance (on 20% held-out test set)

| Metric | Score |
|---|---|
| ROC-AUC | ~0.99 |
| Precision | ~95% |
| Recall | ~90% |
| F1 Score | ~92% |
| Accuracy | ~99% |

> *Note: Results are from a synthetic dataset. Real-world performance depends on actual transaction history.*

---

## 💡 How to Talk About This in an Interview

**"What problem does it solve?"**  
Manual fraud review at scale is impossible. This system flags high-risk transactions automatically so human reviewers only spend time on genuine alerts, not false positives.

**"How does the ML model work?"**  
It's a two-layer ensemble. An Isolation Forest learns the shape of normal transactions unsupervised, then a Random Forest classifier uses that anomaly signal plus transaction features to make a labeled prediction. The combination handles both known fraud patterns and novel attack vectors.

**"How did you handle class imbalance?"**  
The fraud rate is ~2%, so I used `class_weight='balanced'` in the Random Forest instead of oversampling — it's more stable and avoids artificially inflating the training distribution.

**"How would you scale this?"**  
Replace the FastAPI backend with a Kafka consumer reading from a transaction stream, store predictions in a PostgreSQL database with indexes on user_id and timestamp, and add a feedback loop where confirmed fraud labels are used to periodically retrain the model.

---

## 🔭 Possible Extensions

- Connect to a real transaction stream (Kafka / Pub-Sub)
- Add SHAP values for model explainability on each prediction
- Email/SMS alert integration for HIGH risk transactions
- A/B testing framework to compare model versions
- Admin panel to approve / reject flagged transactions and feed corrections back to training

---

## License

MIT — free to use, fork, and adapt.

---

**Author:** Dinesh Kumar  
[GitHub](https://github.com/Danedie04) · [LinkedIn](#) · dineshkumar04workspace@gmail.com
