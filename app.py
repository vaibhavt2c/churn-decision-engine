"""Interactive Streamlit Decision Dashboard for Churn & Retention Engine (FR-8)."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_generator import generate_subscription_dataset
from src.data_validation import validate_dataframe
from src.explain import (
    ProfitConfig,
    compute_expected_profit,
    explain_predictions_shap,
    optimize_profit_threshold,
)
from src.features import build_preprocessor

st.set_page_config(
    page_title="Predictive Churn & Retention Decision Engine",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2rem;
            max-width: 1240px;
        }
        [data-testid="stSidebar"] {
            display: none;
        }
        .risk-banner-high {
            background-color: #fee2e2;
            border-left: 6px solid #dc2626;
            color: #991b1b;
            padding: 1rem 1.25rem;
            border-radius: 0.5rem;
            margin: 0.75rem 0;
        }
        .risk-banner-low {
            background-color: #dbeafe;
            border-left: 6px solid #2563eb;
            color: #1e3a8a;
            padding: 1rem 1.25rem;
            border-radius: 0.5rem;
            margin: 0.75rem 0;
        }
        .risk-banner-med {
            background-color: #fef3c7;
            border-left: 6px solid #d97706;
            color: #92400e;
            padding: 1rem 1.25rem;
            border-radius: 0.5rem;
            margin: 0.75rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "champion_model.joblib"
META_PATH = ARTIFACTS_DIR / "model_metadata.json"


def _bootstrap_cloud_model():
    """Fast, self-contained training bootstrap for Streamlit Community Cloud cold starts."""
    df = generate_subscription_dataset(n_samples=2000, random_state=42)
    X = df.drop(columns=["churn", "customer_id"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    profit_config = ProfitConfig()

    candidates = {
        "logistic_regression_baseline": LogisticRegression(
            class_weight="balanced", max_iter=500, random_state=42
        ),
        "random_forest_challenger": RandomForestClassifier(
            n_estimators=120, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "xgboost_champion": XGBClassifier(
            n_estimators=140,
            max_depth=4,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    leaderboard = []
    best_name = ""
    best_score = -1.0
    best_pipeline = None
    best_metrics = {}

    for name, est in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", est)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        best_pt, _ = optimize_profit_threshold(y_test.to_numpy(), y_prob, profit_config)
        default_pt = compute_expected_profit(y_test.to_numpy(), y_prob, 0.50, profit_config)

        metrics = {
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
            "optimal_threshold": float(best_pt["threshold"]),
            "expected_net_profit": float(best_pt["expected_profit"]),
            "default_threshold_profit": float(default_pt["expected_profit"]),
            "optimal_precision": float(best_pt["precision"]),
            "optimal_recall": float(best_pt["recall"]),
        }
        leaderboard.append({"model": name, **metrics})
        if metrics["pr_auc"] > best_score:
            best_score = metrics["pr_auc"]
            best_name = name
            best_pipeline = pipe
            best_metrics = metrics

    metadata = {
        "champion_model": best_name,
        "champion_metrics": best_metrics,
        "optimal_threshold": best_metrics["optimal_threshold"],
        "leaderboard": leaderboard,
    }
    return best_pipeline, metadata


@st.cache_resource(show_spinner="Initializing Churn Decision Engine...")
def load_model_and_metadata():
    if MODEL_PATH.exists() and META_PATH.exists():
        try:
            pipeline = joblib.load(MODEL_PATH)
            metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
            return pipeline, metadata
        except Exception:
            pass
    return _bootstrap_cloud_model()


pipeline, metadata = load_model_and_metadata()

st.title("Predictive Churn & Retention Decision Engine")
st.caption(
    f"Champion Model: **{metadata['champion_model']}** · "
    f"PR-AUC: **{metadata['champion_metrics']['pr_auc']:.3f}** · "
    f"ROC-AUC: **{metadata['champion_metrics']['roc_auc']:.3f}** · "
    f"Brier Score: **{metadata['champion_metrics']['brier_score']:.3f}**"
)

tab_batch, tab_single, tab_eval = st.tabs(
    ["Batch Decision Dashboard", "Single Account Scorer", "Model Leaderboard & ROI"]
)

with tab_batch:
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([2.2, 1, 1, 1])
    with ctrl_col1:
        uploaded = st.file_uploader("Upload Customer CSV (or use built-in portfolio)", type=["csv"])
    with ctrl_col2:
        ltv = st.number_input("Customer LTV ($)", min_value=100.0, max_value=10000.0, value=1200.0, step=100.0)
    with ctrl_col3:
        c_offer = st.number_input("Retention Offer Cost ($)", min_value=10.0, max_value=2000.0, value=120.0, step=10.0)
    with ctrl_col4:
        p_save = st.slider("Save Probability", min_value=0.10, max_value=0.80, value=0.35, step=0.05)

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    else:
        batch_df = generate_subscription_dataset(n_samples=120, random_state=77)

    report = validate_dataframe(batch_df, require_target=False)
    if not report.is_valid:
        st.error("Schema Validation Failed: " + " | ".join(report.errors))
        st.stop()

    X_batch = batch_df.drop(columns=["customer_id", "churn"], errors="ignore")
    probs = pipeline.predict_proba(X_batch)[:, 1]
    batch_scored = batch_df.copy()
    batch_scored["churn_probability"] = np.round(probs, 4)

    threshold = st.slider(
        "Decision Threshold (Optimize Recall vs. Expected Net Profit)",
        min_value=0.05,
        max_value=0.90,
        value=float(metadata.get("optimal_threshold", 0.42)),
        step=0.01,
    )

    batch_scored["flagged"] = batch_scored["churn_probability"] >= threshold
    batch_scored["risk_tier"] = np.where(
        batch_scored["churn_probability"] >= max(threshold, 0.60),
        "High Risk",
        np.where(batch_scored["churn_probability"] >= threshold, "Medium Risk", "Low Risk"),
    )

    high_risk_df = batch_scored[batch_scored["flagged"]]
    revenue_at_risk = float((high_risk_df["monthly_charges"] * 12).sum())
    est_profit = float(
        (high_risk_df["churn_probability"] * (ltv * p_save - c_offer) - (1 - high_risk_df["churn_probability"]) * c_offer).sum()
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accounts Scored", f"{len(batch_scored):,}")
    k2.metric("Flagged At-Risk Accounts", f"{len(high_risk_df):,}", f"{len(high_risk_df)/len(batch_scored):.1%}")
    k3.metric("Annual Revenue at Risk", f"${revenue_at_risk:,.0f}")
    k4.metric("Expected Net Profit", f"${est_profit:,.0f}")

    if "churn" in batch_scored.columns:
        best_pt, curve_df = optimize_profit_threshold(
            batch_scored["churn"].to_numpy(),
            batch_scored["churn_probability"].to_numpy(),
            ProfitConfig(ltv=ltv, p_save=p_save, c_offer=c_offer),
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df["expected_profit"],
                name="Expected Profit ($)",
                line=dict(color="#2563eb", width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df["recall"] * 100,
                name="Recall (%)",
                yaxis="y2",
                line=dict(color="#dc2626", width=2, dash="dot"),
            )
        )
        fig.add_vline(x=threshold, line_dash="dash", line_color="#111827")
        fig.update_layout(
            title=f"Threshold Trade-off Curve (Profit-Optimal Threshold: {best_pt['threshold']:.2f})",
            xaxis_title="Churn Probability Threshold",
            yaxis_title="Expected Net Profit ($)",
            yaxis2=dict(title="Recall (%)", overlaying="y", side="right", range=[0, 105]),
            height=340,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Prioritized Account Risk Queue")
    display_cols = [
        "customer_id",
        "risk_tier",
        "churn_probability",
        "contract_type",
        "monthly_charges",
        "tenure_months",
        "support_tickets_90d",
        "days_since_last_login",
    ]
    sorted_df = batch_scored.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    st.dataframe(sorted_df[display_cols].head(25), use_container_width=True, hide_index=True)

    selected_id = st.selectbox("Inspect Local SHAP Drivers for Account", sorted_df["customer_id"].head(25))
    selected_row = sorted_df[sorted_df["customer_id"] == selected_id].drop(
        columns=["customer_id", "churn", "churn_probability", "flagged", "risk_tier"], errors="ignore"
    )
    drivers = explain_predictions_shap(pipeline, selected_row, top_k=3)[0]
    st.markdown(f"**Top 3 SHAP Risk Drivers for `{selected_id}`:**")
    d_cols = st.columns(3)
    for col, drv in zip(d_cols, drivers):
        col.metric(drv["label"], f"{drv['shap_value']:+.3f}", drv["direction"])

with tab_single:
    st.subheader("Interactive Single-Account Prediction")
    presets = {
        "Sample 1": {
            "tenure_months": 3, "monthly_charges": 165.0, "total_charges": 495.0,
            "contract_type": "Month-to-Month", "plan_tier": "Growth", "payment_method": "Manual Check",
            "usage_last_30d": 22.0, "usage_prev_30d": 78.0, "support_tickets_90d": 6,
            "nps_score": 3.5, "auto_renew": 0, "days_since_last_login": 24,
        },
        "Sample 2": {
            "tenure_months": 14, "monthly_charges": 145.0, "total_charges": 2030.0,
            "contract_type": "Month-to-Month", "plan_tier": "Growth", "payment_method": "Credit Card",
            "usage_last_30d": 55.0, "usage_prev_30d": 68.0, "support_tickets_90d": 2,
            "nps_score": 6.5, "auto_renew": 1, "days_since_last_login": 9,
        },
        "Sample 3": {
            "tenure_months": 38, "monthly_charges": 440.0, "total_charges": 16720.0,
            "contract_type": "Two-Year", "plan_tier": "Enterprise", "payment_method": "ACH",
            "usage_last_30d": 112.0, "usage_prev_30d": 98.0, "support_tickets_90d": 0,
            "nps_score": 9.4, "auto_renew": 1, "days_since_last_login": 1,
        },
    }
    preset_choice = st.radio("Demo Presets", list(presets.keys()), horizontal=True)
    p = presets[preset_choice]

    c1, c2, c3 = st.columns(3)
    with c1:
        tenure = st.number_input("Tenure (Months)", 0, 120, int(p["tenure_months"]))
        monthly = st.number_input("Monthly Charges ($)", 10.0, 2000.0, float(p["monthly_charges"]))
        total = st.number_input("Total Charges ($)", 0.0, 100000.0, float(p["total_charges"]))
        contract = st.selectbox("Contract Type", ["Month-to-Month", "Annual", "Two-Year"], index=["Month-to-Month", "Annual", "Two-Year"].index(p["contract_type"]))
    with c2:
        plan = st.selectbox("Plan Tier", ["Starter", "Growth", "Enterprise"], index=["Starter", "Growth", "Enterprise"].index(p["plan_tier"]))
        payment = st.selectbox("Payment Method", ["Credit Card", "ACH", "Invoice", "Manual Check"], index=["Credit Card", "ACH", "Invoice", "Manual Check"].index(p["payment_method"]))
        usage_last = st.number_input("Usage Last 30d", 0.0, 300.0, float(p["usage_last_30d"]))
        usage_prev = st.number_input("Usage Prior 30d", 1.0, 300.0, float(p["usage_prev_30d"]))
    with c3:
        tickets = st.number_input("Support Tickets (90d)", 0, 50, int(p["support_tickets_90d"]))
        nps = st.slider("NPS Score", 0.0, 10.0, float(p["nps_score"]), 0.1)
        auto_renew = st.selectbox("Auto-Renew", [1, 0], index=0 if p["auto_renew"] == 1 else 1, format_func=lambda x: "Enabled" if x == 1 else "Disabled")
        days_login = st.number_input("Days Since Last Login", 0, 180, int(p["days_since_last_login"]))

    single_df = pd.DataFrame([{
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": total,
        "contract_type": contract,
        "plan_tier": plan,
        "payment_method": payment,
        "usage_last_30d": usage_last,
        "usage_prev_30d": usage_prev,
        "support_tickets_90d": tickets,
        "nps_score": nps,
        "auto_renew": auto_renew,
        "days_since_last_login": days_login,
    }])

    prob = float(pipeline.predict_proba(single_df)[0, 1])
    opt_thresh = float(metadata.get("optimal_threshold", 0.42))
    drivers = explain_predictions_shap(pipeline, single_df, top_k=3)[0]

    if prob >= max(opt_thresh, 0.60):
        st.markdown(
            f"<div class='risk-banner-high'><strong>HIGH CHURN RISK ({prob:.1%})</strong> — Exceeds decision threshold ({opt_thresh:.0%}). Recommend immediate CSM intervention and targeted retention offer.</div>",
            unsafe_allow_html=True,
        )
    elif prob >= opt_thresh:
        st.markdown(
            f"<div class='risk-banner-med'><strong>MEDIUM CHURN RISK ({prob:.1%})</strong> — Above profit threshold ({opt_thresh:.0%}). Recommend automated re-engagement sequence.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='risk-banner-low'><strong>LOW CHURN RISK ({prob:.1%})</strong> — Account healthy and below threshold ({opt_thresh:.0%}). No discount needed.</div>",
            unsafe_allow_html=True,
        )

    s1, s2, s3 = st.columns(3)
    for col, drv in zip([s1, s2, s3], drivers):
        col.metric(drv["label"], f"{drv['shap_value']:+.3f}", drv["direction"])

with tab_eval:
    st.subheader("Model Benchmark Leaderboard")
    lb_df = pd.DataFrame(metadata.get("leaderboard", []))
    if not lb_df.empty:
        st.dataframe(lb_df, use_container_width=True, hide_index=True)
    else:
        st.info("Run `python -m src.train` to populate the full MLflow leaderboard.")
