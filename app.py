"""
app.py  —  Real-Time Fraud Detection Dashboard
================================================
Run with:   streamlit run app.py

This Streamlit app is the live, interactive face of the fraud detection
project. It auto-trains the model on first launch, then lets you:

  1. Simulate a random transaction and see instant fraud detection
  2. Enter a custom transaction manually and check its risk score
  3. Run a batch of 50 transactions and see the full results table
  4. Review model performance metrics (ROC-AUC, Precision, Recall)
  5. Download the flagged-transactions report as CSV
"""

from __future__ import annotations

import os
import sys
import random
import time

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Make src.* importable when running from project root
sys.path.append(os.path.dirname(__file__))

from src.data_generator import MERCHANT_CATEGORIES, generate_dataset
from src.model_trainer import models_exist, train, load_metadata
from src.predictor import predict

# ---- Page configuration -----------------------------------------------------

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Custom CSS for a clean, dark professional look -------------------------

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B, #FF8C00);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .metric-card {
        background: #1E2130; border-radius: 12px;
        padding: 1.2rem; text-align: center; border: 1px solid #2D3250;
    }
    .metric-value { font-size: 2rem; font-weight: 700; }
    .metric-label { font-size: 0.85rem; color: #888; margin-top: 0.2rem; }
    .fraud-badge {
        background: #FF4B4B22; color: #FF4B4B;
        border: 1px solid #FF4B4B; border-radius: 6px;
        padding: 0.2rem 0.6rem; font-weight: 700; font-size: 0.85rem;
    }
    .safe-badge {
        background: #00C85322; color: #00C853;
        border: 1px solid #00C853; border-radius: 6px;
        padding: 0.2rem 0.6rem; font-weight: 700; font-size: 0.85rem;
    }
    .stProgress > div > div { background-color: #FF4B4B; }
</style>
""", unsafe_allow_html=True)

# ---- Auto-train model if missing --------------------------------------------

if not models_exist():
    with st.spinner("🤖 First launch detected — training fraud detection model (this takes ~15 seconds)..."):
        train(verbose=False)
    st.success("✅ Model trained and ready!")
    st.rerun()

# ---- Session state ----------------------------------------------------------

if "transaction_log" not in st.session_state:
    st.session_state.transaction_log = []

if "total_simulated" not in st.session_state:
    st.session_state.total_simulated = 0

if "total_flagged" not in st.session_state:
    st.session_state.total_flagged = 0

# ---- Sidebar ----------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛡️ Fraud Detection System")
    st.caption("ML-powered real-time transaction monitoring")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Live Monitor", "🔬 Manual Inspection", "📊 Batch Analysis", "📈 Model Performance"],
        label_visibility="collapsed",
    )

    st.divider()

    meta = load_metadata()
    if meta:
        st.markdown("**Model Stats**")
        st.metric("ROC-AUC", f"{meta.get('roc_auc', 0):.4f}")
        st.metric("F1 Score", f"{meta.get('f1_score', 0):.1%}")
        st.metric("Recall",   f"{meta.get('recall', 0):.1%}")

    st.divider()
    st.caption("Built by Dinesh Kumar")
    st.caption("[GitHub](https://github.com/Danedie04)")

# =============================================================================
# PAGE: Live Monitor
# =============================================================================

def make_random_transaction(force_fraud: bool = False) -> dict:
    """Generate a random transaction dict, optionally forcing fraud patterns."""
    rng = random.Random()

    if force_fraud:
        return {
            "amount": round(rng.uniform(1500, 5000), 2),
            "hour_of_day": rng.randint(1, 4),
            "day_of_week": rng.randint(0, 6),
            "merchant_category": rng.choice([5, 6]),
            "transactions_last_24h": rng.randint(12, 20),
            "amount_vs_avg_ratio": round(rng.uniform(7, 15), 2),
            "is_international": 1,
            "account_age_days": rng.randint(1, 10),
        }
    else:
        return {
            "amount": round(rng.lognormvariate(4.5, 0.8), 2),
            "hour_of_day": rng.randint(8, 21),
            "day_of_week": rng.randint(0, 6),
            "merchant_category": rng.randint(0, 5),
            "transactions_last_24h": rng.randint(1, 4),
            "amount_vs_avg_ratio": round(rng.uniform(0.5, 2.5), 2),
            "is_international": rng.randint(0, 1),
            "account_age_days": rng.randint(100, 3650),
        }


def risk_color(level: str) -> str:
    return {"HIGH": "#FF4B4B", "MEDIUM": "#FFA500", "LOW": "#00C853"}.get(level, "#888")


def risk_emoji(level: str) -> str:
    return {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(level, "⚪")


if "🏠 Live Monitor" in page:
    st.markdown('<p class="main-header">🛡️ Real-Time Fraud Detection</p>', unsafe_allow_html=True)
    st.caption("Simulate transactions and watch the ML model flag fraud in real time.")

    # --- Top metrics ---
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Transactions Checked", st.session_state.total_simulated)
    m2.metric("Fraud Alerts", st.session_state.total_flagged)
    fraud_pct = (
        st.session_state.total_flagged / st.session_state.total_simulated * 100
        if st.session_state.total_simulated > 0 else 0
    )
    m3.metric("Fraud Rate", f"{fraud_pct:.1f}%")
    m4.metric("Model Status", "✅ Active")

    st.divider()

    # --- Simulation controls ---
    col_a, col_b, col_c = st.columns([2, 2, 3])

    simulate_random = col_a.button("⚡ Simulate Transaction", use_container_width=True)
    simulate_fraud  = col_b.button("🚨 Simulate Fraud Attempt", use_container_width=True)

    if simulate_random or simulate_fraud:
        txn = make_random_transaction(force_fraud=simulate_fraud)
        result = predict(txn)

        st.session_state.total_simulated += 1
        if result["is_fraud"]:
            st.session_state.total_flagged += 1

        # Log entry
        log_entry = {
            "Transaction": f"TXN-{random.randint(10000, 99999)}",
            "Amount ($)": f"{txn['amount']:,.2f}",
            "Merchant": result["merchant_name"],
            "Hour": f"{txn['hour_of_day']:02d}:00",
            "Risk Score": result["risk_score"],
            "Risk Level": result["risk_level"],
            "Status": "🚨 FRAUD" if result["is_fraud"] else "✅ SAFE",
        }
        st.session_state.transaction_log.insert(0, log_entry)

        # --- Result card ---
        verdict_color = risk_color(result["risk_level"])

        with st.container(border=True):
            r1, r2, r3 = st.columns([3, 2, 3])

            with r1:
                st.markdown(f"**Status:** {'🚨 FRAUD DETECTED' if result['is_fraud'] else '✅ TRANSACTION APPROVED'}")
                st.markdown(f"**Amount:** ${txn['amount']:,.2f}")
                st.markdown(f"**Merchant:** {result['merchant_name']}")
                st.markdown(f"**Time:** {txn['hour_of_day']:02d}:00")

            with r2:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result["risk_score"] * 100,
                    title={"text": "Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": verdict_color},
                        "steps": [
                            {"range": [0, 30],  "color": "#1E2130"},
                            {"range": [30, 65], "color": "#2D2A1E"},
                            {"range": [65, 100],"color": "#2D1E1E"},
                        ],
                        "threshold": {"line": {"color": verdict_color, "width": 4}, "value": result["risk_score"] * 100},
                    },
                ))
                fig.update_layout(height=200, margin=dict(l=20, r=20, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

            with r3:
                st.markdown(f"**Risk Level:** {risk_emoji(result['risk_level'])} {result['risk_level']}")
                st.markdown(f"**Recommendation:**")
                st.info(result["recommendation"])
                st.markdown("**Risk Factors:**")
                for factor in result["risk_factors"]:
                    st.markdown(f"• {factor}")

    # --- Transaction Log ---
    st.divider()
    st.markdown("#### 📋 Transaction Log")

    if st.session_state.transaction_log:
        log_df = pd.DataFrame(st.session_state.transaction_log)

        def highlight_rows(row):
            if "FRAUD" in str(row.get("Status", "")):
                return ["background-color: #3D1515"] * len(row)
            return [""] * len(row)

        styled = log_df.head(20).style.apply(highlight_rows, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True)

        csv = log_df.to_csv(index=False)
        st.download_button("⬇️ Download Log as CSV", csv, "fraud_log.csv", "text/csv")

        if st.button("🗑️ Clear Log"):
            st.session_state.transaction_log = []
            st.session_state.total_simulated = 0
            st.session_state.total_flagged   = 0
            st.rerun()
    else:
        st.info("No transactions yet — click 'Simulate Transaction' to start!")

# =============================================================================
# PAGE: Manual Inspection
# =============================================================================

elif "🔬 Manual Inspection" in page:
    st.markdown('<p class="main-header">🔬 Manual Transaction Inspection</p>', unsafe_allow_html=True)
    st.caption("Enter transaction details manually and get an instant fraud risk assessment.")

    with st.form("manual_form"):
        c1, c2 = st.columns(2)

        amount = c1.number_input("Transaction Amount ($)", min_value=0.01, value=250.0, step=10.0)
        merchant = c2.selectbox("Merchant Category", options=list(MERCHANT_CATEGORIES.items()),
                                format_func=lambda x: f"{x[0]} — {x[1]}")

        hour = c1.slider("Hour of Day", 0, 23, 14)
        dow  = c2.selectbox("Day of Week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])

        txn_freq = c1.slider("Transactions in Last 24h", 1, 25, 2)
        amt_ratio = c2.slider("Amount vs. User Average (ratio)", 0.1, 20.0, 1.2, step=0.1)
        is_intl = c1.checkbox("International / Foreign Transaction")
        acc_age = c2.number_input("Account Age (days)", min_value=0, value=365)

        submitted = st.form_submit_button("🔍 Analyze Transaction", use_container_width=True)

    if submitted:
        txn = {
            "amount": amount,
            "hour_of_day": hour,
            "day_of_week": ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"].index(dow),
            "merchant_category": merchant[0],
            "transactions_last_24h": txn_freq,
            "amount_vs_avg_ratio": amt_ratio,
            "is_international": int(is_intl),
            "account_age_days": int(acc_age),
        }
        result = predict(txn)
        color  = risk_color(result["risk_level"])

        st.divider()
        a, b = st.columns([1, 1])

        with a:
            st.markdown(f"### {risk_emoji(result['risk_level'])} {result['risk_level']} RISK")
            st.metric("Risk Score", f"{result['risk_score']:.1%}")
            st.metric("Confidence", f"{result['confidence']:.1%}")
            st.metric("Anomaly Score", f"{result['anomaly_score']:.4f}")
            st.markdown("---")
            st.markdown("**Recommendation**")
            if result["risk_level"] == "HIGH":
                st.error(result["recommendation"])
            elif result["risk_level"] == "MEDIUM":
                st.warning(result["recommendation"])
            else:
                st.success(result["recommendation"])

        with b:
            st.markdown("**Risk Factor Breakdown**")
            for f in result["risk_factors"]:
                st.markdown(f"• {f}")

            fig_bar = go.Figure(go.Bar(
                x=[result["risk_score"] * 100],
                y=["Risk Score"],
                orientation="h",
                marker_color=color,
                text=[f"{result['risk_score']:.1%}"],
                textposition="outside",
            ))
            fig_bar.update_layout(
                xaxis=dict(range=[0, 100], showgrid=False),
                yaxis=dict(showticklabels=False),
                height=120,
                margin=dict(l=0, r=40, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

# =============================================================================
# PAGE: Batch Analysis
# =============================================================================

elif "📊 Batch Analysis" in page:
    st.markdown('<p class="main-header">📊 Batch Transaction Analysis</p>', unsafe_allow_html=True)
    st.caption("Generate and analyze 50 transactions at once to see the model's aggregate behavior.")

    if st.button("🔄 Generate & Analyze 50 Transactions", use_container_width=True):
        with st.spinner("Running batch fraud detection..."):
            batch_df = generate_dataset(n_samples=50, random_state=random.randint(1, 9999))
            results = []

            for _, row in batch_df.iterrows():
                txn = row[["amount","hour_of_day","day_of_week","merchant_category",
                            "transactions_last_24h","amount_vs_avg_ratio",
                            "is_international","account_age_days"]].to_dict()
                r = predict(txn)
                results.append({
                    "Amount ($)": f"{row['amount']:,.2f}",
                    "Merchant": MERCHANT_CATEGORIES[int(row["merchant_category"])],
                    "Hour": f"{int(row['hour_of_day']):02d}:00",
                    "Freq (24h)": int(row["transactions_last_24h"]),
                    "Risk Score": round(r["risk_score"], 3),
                    "Risk Level": r["risk_level"],
                    "Status": "🚨 FRAUD" if r["is_fraud"] else "✅ SAFE",
                    "Actual Label": "Fraud" if row["is_fraud"] else "Normal",
                })

            res_df = pd.DataFrame(results)

        # Summary stats
        fraud_count = res_df["Status"].str.contains("FRAUD").sum()
        s1, s2, s3 = st.columns(3)
        s1.metric("Total Checked", len(res_df))
        s2.metric("Flagged", fraud_count)
        s3.metric("Fraud Rate", f"{fraud_count/len(res_df):.1%}")

        # Charts
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_pie = px.pie(
                res_df, names="Risk Level",
                color="Risk Level",
                color_discrete_map={"HIGH": "#FF4B4B", "MEDIUM": "#FFA500", "LOW": "#00C853"},
                title="Risk Level Distribution",
            )
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_pie, use_container_width=True)

        with ch2:
            merchant_fraud = (
                res_df.assign(Fraud=res_df["Status"].str.contains("FRAUD").astype(int))
                .groupby("Merchant")["Fraud"].mean().reset_index()
            )
            fig_bar = px.bar(
                merchant_fraud, x="Merchant", y="Fraud",
                color="Fraud", color_continuous_scale=["#00C853", "#FF4B4B"],
                title="Fraud Rate by Merchant Category",
                labels={"Fraud": "Fraud Rate"},
            )
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        # Table
        def color_status(val):
            return "color: #FF4B4B; font-weight: bold" if "FRAUD" in str(val) else "color: #00C853"

        styled_df = res_df.style.applymap(color_status, subset=["Status"])
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        csv = res_df.to_csv(index=False)
        st.download_button("⬇️ Download Batch Report", csv, "batch_fraud_report.csv", "text/csv")

# =============================================================================
# PAGE: Model Performance
# =============================================================================

elif "📈 Model Performance" in page:
    st.markdown('<p class="main-header">📈 Model Performance Metrics</p>', unsafe_allow_html=True)
    st.caption("Evaluation results from the last training run on 20% held-out test data.")

    meta = load_metadata()
    if not meta:
        st.warning("No model metadata found. Retrain the model from the terminal.")
    else:
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Accuracy",  f"{meta.get('accuracy', 0):.1%}")
        p2.metric("Precision", f"{meta.get('precision', 0):.1%}")
        p3.metric("Recall",    f"{meta.get('recall', 0):.1%}")
        p4.metric("F1 Score",  f"{meta.get('f1_score', 0):.1%}")
        p5.metric("ROC-AUC",   f"{meta.get('roc_auc', 0):.4f}")

        st.divider()

        cm = meta.get("confusion_matrix", [[0, 0], [0, 0]])
        cm_arr = np.array(cm)
        labels = ["Normal", "Fraud"]

        fig_cm = px.imshow(
            cm_arr,
            x=labels, y=labels,
            color_continuous_scale=["#1E2130", "#FF4B4B"],
            text_auto=True,
            title="Confusion Matrix",
            labels={"x": "Predicted", "y": "Actual"},
        )
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=350)

        left, right = st.columns(2)
        with left:
            st.plotly_chart(fig_cm, use_container_width=True)

        with right:
            st.markdown("#### Training Details")
            st.markdown(f"- **Training samples:** {meta.get('n_training_samples', 'N/A'):,}")
            st.markdown(f"- **Test samples:** {meta.get('n_test_samples', 'N/A'):,}")
            st.markdown(f"- **Fraud rate (train):** {meta.get('fraud_rate_train', 0):.1%}")
            st.markdown(f"- **Training time:** {meta.get('training_time_seconds', 0):.1f}s")
            st.markdown("---")
            st.markdown("#### Architecture")
            st.markdown("- Layer 1: **IsolationForest** (anomaly scorer)")
            st.markdown("- Layer 2: **RandomForestClassifier** (classifier)")
            st.markdown("- Class balancing: `class_weight='balanced'`")
            st.markdown("- Outlier detection: IQR-based anomaly score as feature")
