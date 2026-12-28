# RetainIQ — End-to-End Customer Churn Prediction System

A production-style, portfolio-grade **Customer Churn Prediction, Explainability, Retention & Drift Monitoring** application built with **Python, Pandas, Scikit-learn, XGBoost, SHAP, SQLite (SQL), Streamlit, and Plotly**.

Designed to reflect real-world retention challenges across **Telecom, OTT Streaming, Digital Banking, and B2B SaaS Subscription** industries.

---

## Key Features

- **Customer Data Analysis & Quality Audit:** Detects duplicate accounts, invalid numeric values, null targets, and missingness patterns.
- **Chronological, Zero-Leakage ML Pipeline:** Uses chronological Train, Validation, and Test splits with preprocessing fitted exclusively on training data.
- **Model Comparison & Hybrid Sentinel Engine:** Benchmarks Logistic Regression, Random Forest, XGBoost, and a Hybrid Sentinel model using multiple classification and calibration metrics.
- **Explainable Risk Drivers:** Uses SHAP and Logistic Regression coefficients to explain global and individual customer churn risk.
- **High-Risk Priority Queue:** Ranks accounts by churn probability and annual revenue at risk.
- **Driver-Aware Retention Playbook:** Recommends tailored retention actions with estimated cost, expected ARR saved, ROI, and outreach drafts.
- **Interactive Live Predictor:** Supports individual customer scoring, what-if simulations, and batch CSV scoring.
- **Model Performance & Drift Monitoring:** Includes PSI, KS-test drift monitoring, performance tracking, and threshold optimization.
- **Read-Only SQL Analytics Studio:** Supports analytical queries using CTEs, joins, and window functions.

---

## Architecture

```mermaid
flowchart LR
    Raw["Raw Customer Data"] --> Audit["Data Audit & Cleaning"]
    Audit --> DB[("SQLite Database")]
    Audit --> Split["Chronological Split"]
    Split --> FE["Feature Engineering"]
    FE --> Models["LR · RF · XGBoost · Hybrid"]
    Models --> Eval["Evaluation · SHAP · Drift"]
    Models --> UI["Streamlit + Plotly Dashboard"]
    DB <--> UI
```

---

## Held-Out Test Results

| Model | Test ROC-AUC | Test PR-AUC | F1 Score | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| Naive Baseline | 0.5000 | 0.2553 | 0.0000 | 0.2553 |
| Logistic Regression | 0.9135 | 0.7983 | 0.6944 | 0.0995 |
| Random Forest | 0.9058 | 0.7878 | 0.7143 | 0.1044 |
| XGBoost | 0.9059 | 0.7869 | 0.7101 | 0.1043 |
| **Hybrid Sentinel** | **0.9107** | **0.7971** | **0.7196** | **0.1010** |

**Hybrid Sentinel 95% Bootstrapped Confidence Intervals:**
- ROC-AUC: 0.8891–0.9292
- PR-AUC: 0.7452–0.8388

*Results are based on the project's generated dataset and held-out test split.*

---

## Technology Stack

- **Programming:** Python, SQL
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Explainability:** SHAP
- **Database:** SQLite
- **Visualization:** Plotly
- **Dashboard:** Streamlit
- **Testing:** Pytest

---

## Project Structure

```text
customer-churn-prediction/
├── app.py
├── requirements.txt
├── .streamlit/
├── sql/
│   ├── schema.sql
│   └── analytics_queries.sql
├── src/
│   ├── config.py
│   ├── data_generator.py
│   ├── database.py
│   ├── features.py
│   ├── train.py
│   ├── predictor.py
│   ├── recommendations.py
│   └── monitoring.py
├── ui/
│   ├── styles.py
│   ├── charts.py
│   └── views/
├── tests/
│   └── test_pipeline.py
├── data/
└── artifacts/
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the ML training and database pipeline
python -m src.train

# Launch the Streamlit dashboard
streamlit run app.py

# Run automated tests
pytest -q
```

---

## Industry Use Cases

- **Telecom:** Identify customers at risk of leaving based on usage patterns, service issues, and billing behavior.
- **OTT Streaming:** Detect declining engagement and subscription cancellation risk.
- **Digital Banking:** Identify customer attrition through transaction patterns and service interactions.
- **B2B SaaS:** Prioritize high-value renewals using customer health scores and revenue-at-risk analysis.

---

## Project Purpose

RetainIQ demonstrates an end-to-end machine learning workflow, from data preparation and model development to explainability, customer retention recommendations, monitoring, and interactive analytics.