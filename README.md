# Predictive Churn & Retention Decision Engine

> **15-Second Summary:** An end-to-end production ML system that predicts subscription churn, explains per-account risk drivers in plain English with **SHAP**, optimizes intervention thresholds for **maximum expected net profit**, and serves real-time predictions via **FastAPI** and a **Streamlit** decision dashboard.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Optuna_Tuned-1572B6)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2)
![CI](https://img.shields.io/badge/CI-Ruff_%2B_Pytest-22C55E)

---

## Business Problem & ROI Framing

Subscription teams lose recurring revenue when at-risk accounts cancel without warning. Blanket retention discounts erode margins, while manual account reviews do not scale.

Instead of stopping at a static `0.50` probability cutoff, this engine optimizes the decision threshold directly against a configurable business cost matrix:

$$\text{Expected Profit} = (TP \times (\text{LTV} \times p_{\text{save}} - C_{\text{offer}})) - (FP \times C_{\text{offer}})$$

---

## System Architecture

```text
Raw Customer Data (CSV / JSON)
        │
        ▼
[1. Schema & Quality Gate] ───────▶ src/data_validation.py (blocks missing IDs, negative tenure)
        │
        ▼
[2. Leakage-Free Pipeline] ───────▶ src/features.py (DomainFeatureEngineer + ColumnTransformer)
        │
        ▼
[3. Modeling & MLflow] ───────────▶ src/train.py (LogReg Baseline vs. RF vs. Optuna XGBoost)
        │
        ▼
[4. Profit & SHAP Engine] ────────▶ src/explain.py (Cost-matrix optimizer + Top-3 local SHAP drivers)
        │
        ├──▶ FastAPI REST Service  (api/main.py  -> /health, /predict, /predict-batch, /docs)
        └──▶ Streamlit Dashboard   (app.py       -> KPIs, Threshold Slider, Risk Queue, SHAP Cards)
```

---

## Target Success Metrics

| Metric Category | Metric | Target |
| :--- | :--- | :--- |
| **Discrimination (Imbalanced)** | PR-AUC | >= 0.78 |
| **Overall Ranking** | ROC-AUC | >= 0.85 |
| **Probability Calibration** | Brier Score | < 0.14 |
| **Business Impact** | Expected Net Profit Lift | >= 15% over baseline |
| **API Performance** | Inference Latency (p95) | < 150 ms |
| **Engineering Rigor** | Automated Tests & Linting | `pytest` + `ruff` via GitHub Actions |

---

## Repository Structure

```text
churn-decision-engine/
├── .github/workflows/ci.yml    # Automated linting (ruff) + unit/API tests (pytest)
├── api/
│   └── main.py                 # FastAPI serving endpoints + Pydantic schemas
├── data/
│   └── sample_customers.csv    # 50-row sample CSV ready for batch scoring
├── notebooks/
│   ├── 01_eda.ipynb            # Data profiling, class balance, leakage checks
│   └── 02_error_analysis.ipynb # Slice-based error analysis & calibration plots
├── src/
│   ├── data_generator.py       # Realistic synthetic subscription data generator
│   ├── data_validation.py      # Strict schema & business rule assertions
│   ├── features.py             # Leakage-free scikit-learn Pipeline + 3 engineered features
│   ├── train.py                # Baseline vs. RF vs. Optuna XGBoost + MLflow tracking
│   └── explain.py              # Profit-threshold optimizer & local SHAP explainer
├── tests/
│   ├── test_pipeline.py        # Preprocessing, validation & profit formula unit tests
│   └── test_api.py             # FastAPI TestClient endpoint tests
├── app.py                      # Interactive Streamlit decision dashboard
├── Dockerfile                  # Production container image
├── docker-compose.yml          # Multi-service API + Streamlit orchestration
├── pyproject.toml              # Ruff & Pytest configuration
├── requirements.txt            # Pinned dependencies
└── README.md
```

---

## Quickstart (Local Setup)

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/vaibhavt2c/churn-decision-engine.git
cd churn-decision-engine
python -m venv .venv
```

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Train Models & Log Experiments to MLflow
```bash
python -m src.train
```
This validates the dataset, trains **Logistic Regression (Baseline)**, **Random Forest**, and **Optuna-tuned XGBoost**, logs all metrics to MLflow, and saves the champion artifact to `artifacts/champion_model.joblib`.

To inspect experiment runs locally:
```bash
mlflow ui
```

### 3. Launch the Streamlit Decision Dashboard
```bash
streamlit run app.py
```

### 4. Launch the FastAPI Backend
```bash
uvicorn api.main:app --reload --port 8000
```
Interactive Swagger API docs are available at `http://localhost:8000/docs`.

### 5. Run with Docker Compose (One Command)
```bash
docker-compose up --build
```
- **FastAPI Docs:** `http://localhost:8000/docs`
- **Streamlit Dashboard:** `http://localhost:8501`

---

## API Usage Example

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST-10421",
    "tenure_months": 4,
    "monthly_charges": 159.0,
    "total_charges": 636.0,
    "contract_type": "Month-to-Month",
    "plan_tier": "Growth",
    "payment_method": "Manual Check",
    "usage_last_30d": 25.0,
    "usage_prev_30d": 80.0,
    "support_tickets_90d": 5,
    "nps_score": 4.0,
    "auto_renew": 0,
    "days_since_last_login": 21
  }'
```

---

## Running Tests & Linting

```bash
ruff check src api tests app.py
pytest -v
```

---

## Engineering Trade-offs & Error Analysis

* **Leakage Prevention:** All imputation (`SimpleImputer`), scaling (`StandardScaler`), one-hot encoding (`OneHotEncoder`), and domain feature engineering (`tickets_per_month`, `usage_trend_30d`, `spend_to_tenure_ratio`) live strictly inside a single serialized `scikit-learn` `Pipeline` fitted only on training folds.
* **PR-AUC Over Accuracy:** Because churn is imbalanced, PR-AUC and Brier Score are tracked alongside Expected Net Profit rather than relying on accuracy or default `0.50` cutoffs.
* **Explainability vs. Latency:** `shap.TreeExplainer` provides exact local feature attributions for tree ensembles within the `< 150 ms` p95 API latency budget, falling back cleanly to linear feature contributions if a Logistic Regression model is promoted.
---

## Deploy to Streamlit Community Cloud

This repository is pre-configured for one-click deployment on **Streamlit Community Cloud** (`.streamlit/config.toml` + lean `requirements.txt` + automatic cold-start model bootstrap):

1. Push this repository to GitHub (`https://github.com/vaibhavt2c/churn-decision-engine`).
2. Open [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch `main`, and main file path `app.py`.
4. Under **Advanced settings**, select **Python 3.11** and click **Deploy**.
5. Once live, add your public `https://<your-app>.streamlit.app` link at the top of this README.
