# RetainIQ — End-to-End Customer Churn Prediction System

A production-style, portfolio-grade **Customer Churn Prediction, Explainability, Retention & Drift Monitoring** application built with **Python, Pandas, Scikit-learn, XGBoost, SHAP, SQLite (SQL), Streamlit, and Plotly**.

Designed to reflect real-world retention challenges across **Telecom (Airtel, Jio), OTT Streaming (Netflix), Digital Banking, and B2B SaaS Subscription** companies.

---

## Key Features

- **Customer Data Analysis & Quality Audit**: Automated ingestion audit detecting duplicate accounts, invalid numeric values, null targets, and missingness patterns (`nps_score`, `avg_monthly_usage_index`, `total_charges`) before train-only imputation.
- **Chronological, Zero-Leakage ML Pipeline**: Strict out-of-time split (`Train: Jan–Aug 2026`, `Val: Sep–Oct 2026`, `Test: Nov–Dec 2026`) with preprocessing (`ColumnTransformer`, median imputation, `StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`) fit **exclusively** on training data.
- **Model Comparison & Hybrid Sentinel Engine**: Benchmarks **Naive Baseline**, **Logistic Regression**, **Random Forest**, **XGBoost**, and **Hybrid Sentinel (`0.60 XGBoost + 0.40 Logistic Regression`)** using ROC-AUC, PR-AUC, F1, Precision, Recall, Brier Score, Calibration Curves, and bootstrapped 95% confidence intervals.
- **Explainable Risk Drivers (SHAP + Linear Log-Odds)**: Global and per-customer feature attributions blended across XGBoost `TreeSHAP` and regularized Logistic Regression coefficients.
- **High-Risk Priority Queue**: Ranks accounts by `Churn Probability × Annual Revenue` (ARR at Risk) with dynamic threshold sliders, multi-vertical filters, CSV export, and SQLite logging.
- **Driver-Aware Retention Playbook Engine**: Recommends tailored retention actions (Billing Recovery, Annual Lock-In, Support Rescue, Executive QBR, Usage Re-Engagement, Plan Right-Sizing) with estimated cost, expected ARR saved, ROI %, SLA urgency, and personalized outreach drafts.
- **Interactive Live Predictor & What-If Simulator**: Real-time single-customer scoring, intervention toggles showing before/after risk drop, and batch CSV scoring.
- **Model Performance & Drift Monitoring**: Slice-based error analysis, rolling monthly ROC-AUC/PR-AUC tracking, **PSI & two-sample KS-test** drift monitoring with interactive stress-testing, profit-threshold optimization, and SQLite monitoring logs.
- **Safe Read-Only SQL Analytics Studio**: Explore normalized tables and analytical views with CTEs, joins, and window functions (`LAG`, `RANK`, `NTILE`).

---

## Architecture

```mermaid
flowchart LR
    Raw["raw_customers_dirty.csv<br/>(6,018 rows w/ anomalies)"] --> Audit["Data Audit & Cleaning<br/>(5,986 clean rows)"]
    Audit --> DB[("SQLite DB<br/>customers, billing, tickets,<br/>predictions_log, campaigns,<br/>model_monitoring_runs")]
    Audit --> Split["Chronological Split<br/>Train / Val / Test"]
    Split --> FE["Leak-Free Pipeline<br/>FeatureEngineer + ColumnTransformer"]
    FE --> Models["LR · RF · XGBoost<br/>Hybrid Sentinel (XGB+LR)"]
    Models --> Eval["Metrics, 95% CIs, Slices,<br/>SHAP, Calibration, PSI Drift"]
    Models --> UI["Streamlit + Plotly Dashboard<br/>8 Interactive Views"]
    DB <--> UI
```

---

## Held-Out Out-of-Time Test Results (`Nov–Dec 2026`, `n = 995`)

| Model | 5-Fold CV AUC | Test ROC-AUC | Test PR-AUC | F1 | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Baseline | 0.5000 | 0.5000 | 0.2553 | 0.0000 | 0.2553 |
| Logistic Regression | 0.9161 | 0.9135 | 0.7983 | 0.6944 | 0.0995 |
| Random Forest | 0.9088 | 0.9058 | 0.7878 | 0.7143 | 0.1044 |
| XGBoost | 0.9081 | 0.9059 | 0.7869 | 0.7101 | 0.1043 |
| **Hybrid Sentinel (XGB + LR)** | **0.9131** | **0.9107** | **0.7971** | **0.7196** | **0.1010** |

- **95% Bootstrapped CIs (Hybrid Sentinel, held-out Test)**: ROC-AUC `[0.8891, 0.9292]`, PR-AUC `[0.7452, 0.8388]`

- **Data Churn Rate**: `23.49%` (clean portfolio across `Enterprise`, `Mid-Market`, and `SMB`)
- **Production Drift Check (Nov–Dec vs Jan–Aug)**: `Healthy` (`max PSI = 0.0472`)
- **Serialized Model Bundle**: `~4.6 MB` (`artifacts/churn_model_bundle.joblib`)

---

## Project Structure

```text
customer-churn-prediction/
├── app.py                     # Streamlit entrypoint & multipage navigation
├── requirements.txt
├── .streamlit/config.toml     # Crisp light-mode SaaS theme
├── sql/
│   ├── schema.sql             # Normalized schema, indexes & analytical views
│   └── analytics_queries.sql  # 7 portfolio SQL queries (CTEs & window functions)
├── src/
│   ├── config.py              # Paths, features, thresholds, design palette
│   ├── data_generator.py      # Multi-vertical synthetic data + dirty extract & audit
│   ├── database.py            # SQLite loader, CRUD & read-only SQL guard
│   ├── features.py            # Stateless domain features & ColumnTransformer
│   ├── train.py               # Reproducible end-to-end training & artifact writer
│   ├── predictor.py           # Cached scoring, SHAP+LR explanations, batch scoring
│   ├── recommendations.py     # Playbooks, ROI estimator & outreach drafts
│   └── monitoring.py          # PSI, KS-test drift & profit-threshold curve
├── ui/
│   ├── styles.py              # Custom SaaS CSS & KPI components
│   ├── charts.py              # Reusable Plotly chart builders
│   └── views/                 # 8 interactive dashboard pages
├── tests/
│   └── test_pipeline.py       # Pytest verification suite
├── data/                      # Generated CSVs & churn_analytics.db
└── artifacts/                 # Trained bundle, metrics JSON, SHAP & drift baselines
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the end-to-end ML training, evaluation & SQLite pipeline
python -m src.train

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py

# 4. Run automated tests
pytest -q
```

---

## Industry Use Cases

- **Telecom (Airtel / Jio)**: Identify postpaid & fiber churn from data-usage decline, outage tickets, and ARPU shifts; deploy annual bundle lock-in offers.
- **OTT Streaming (Netflix)**: Flag silent churn from login inactivity, watch-hour contraction, and failed card retries; trigger re-engagement nudges & ad-tier saves.
- **Banks & FinTech**: Detect attrition in credit cards & salary accounts via transaction velocity decline, unresolved disputes, and fee sensitivity.
- **B2B SaaS / Cloud**: Prioritize high-ARR renewals using health score, seat utilization, NPS, and Executive QBR rescue playbooks.
