"""Comprehensive pytest suite for RetainIQ End-to-End Customer Churn Prediction System."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DATA_QUALITY_PATH,
    DB_PATH,
    DRIFT_BASELINE_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_METRICS_PATH,
    SCORED_PORTFOLIO_PATH,
)
from src.data_generator import audit_and_clean_raw_data, generate_datasets
from src.database import (
    create_retention_campaign,
    init_database,
    is_safe_readonly_sql,
    load_core_tables,
    load_saved_sql_queries,
    log_predictions,
    run_readonly_query,
)
from src.features import RAW_MODEL_FEATURES, ChurnFeatureEngineer
from src.monitoring import compute_psi, compute_threshold_profit_curve, evaluate_drift, psi_status
from src.predictor import ChurnPredictor
from src.recommendations import recommend_for_customer, simulate_portfolio_roi


def test_data_generation_and_audit_cleans_anomalies(tmp_path: Path) -> None:
    df, billing_df, tickets_df = generate_datasets(n_customers=300, seed=7, save_raw_csv=False)
    assert len(df) == 300
    assert len(billing_df) == 900
    assert set(df["churned"].unique()).issubset({0, 1})
    assert (df["monthly_charges"] > 0).all()
    assert tickets_df["customer_id"].isin(df["customer_id"]).all()

    # Inject duplicate + invalid row and confirm audit cleans them
    dirty = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dirty.loc[1, "monthly_charges"] = -50.0
    dirty.loc[2, "churned"] = np.nan
    clean, audit = audit_and_clean_raw_data(dirty)
    assert audit["duplicates_dropped"] == 1
    assert audit["null_target_dropped"] == 1
    assert audit["invalid_monthly_charges_dropped"] == 1
    assert len(clean) == 298


def test_feature_engineer_creates_expected_features_without_crashing() -> None:
    df, _, _ = generate_datasets(n_customers=40, seed=11, save_raw_csv=False)
    fe = ChurnFeatureEngineer()
    out = fe.fit_transform(df[RAW_MODEL_FEATURES])
    for col in (
        "usage_per_dollar",
        "tickets_per_month",
        "payment_failure_rate",
        "engagement_index",
        "charge_to_tenure_ratio",
        "contract_risk_flag",
        "autopay_protection_flag",
        "nps_score_missing",
    ):
        assert col in out.columns
        assert out[col].isna().sum() == 0


def test_sql_readonly_guard_blocks_mutations() -> None:
    assert is_safe_readonly_sql("SELECT * FROM customers LIMIT 5;")[0] is True
    assert is_safe_readonly_sql("WITH x AS (SELECT 1) SELECT * FROM x")[0] is True
    assert is_safe_readonly_sql("DROP TABLE customers;")[0] is False
    assert is_safe_readonly_sql("DELETE FROM customers WHERE 1=1")[0] is False
    assert is_safe_readonly_sql("SELECT 1; DROP TABLE customers;")[0] is False
    assert is_safe_readonly_sql("UPDATE customers SET churned = 0")[0] is False


def test_sqlite_temp_db_roundtrip_and_campaign_crud(tmp_path: Path) -> None:
    tmp_db = tmp_path / "test_churn.db"
    df, billing_df, tickets_df = generate_datasets(n_customers=80, seed=19, save_raw_csv=False)
    load_core_tables(df, billing_df, tickets_df, db_path=tmp_db)

    res = run_readonly_query("SELECT COUNT(*) AS cnt FROM customers;", db_path=tmp_db)
    assert int(res["cnt"].iloc[0]) == 80

    scored = df.head(10).copy()
    scored["churn_probability"] = 0.72
    scored["risk_tier"] = "High"
    scored["annual_revenue_at_risk"] = scored["annual_revenue"] * 0.72
    scored["top_driver"] = "Low Health Score"
    scored["recommended_action"] = "Executive QBR & Value Realization"
    n_logged = log_predictions(scored, model_version="test-v1", source="pytest", db_path=tmp_db)
    assert n_logged == 10

    cid = create_retention_campaign(
        campaign_name="Test Wave",
        segment_filter="All",
        risk_tier="High",
        playbook_title="Annual Contract Migration Offer",
        channel="Email",
        members_df=scored,
        estimated_cost=1200.0,
        expected_arr_saved=6500.0,
        db_path=tmp_db,
    )
    assert cid >= 1
    view_df = run_readonly_query("SELECT * FROM v_latest_customer_risk WHERE churn_probability IS NOT NULL;", db_path=tmp_db)
    assert len(view_df) == 10


def test_production_artifacts_and_saved_sql_queries() -> None:
    assert MODEL_BUNDLE_PATH.exists()
    assert MODEL_METRICS_PATH.exists()
    assert DATA_QUALITY_PATH.exists()
    assert DRIFT_BASELINE_PATH.exists()
    assert SCORED_PORTFOLIO_PATH.exists()
    assert DB_PATH.exists()

    metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
    champ = metrics["champion_name"]
    test_m = metrics["models"][champ]["test_metrics"]
    assert test_m["roc_auc"] > 0.80
    assert test_m["pr_auc"] > 0.60
    assert test_m["f1"] > 0.55

    # Execute every portfolio query from sql/analytics_queries.sql against real DB
    queries = load_saved_sql_queries()
    assert len(queries) >= 6
    for label, sql in queries.items():
        res = run_readonly_query(sql)
        assert isinstance(res, pd.DataFrame), f"Failed query: {label}"


def test_predictor_single_batch_and_explanations() -> None:
    predictor = ChurnPredictor(MODEL_BUNDLE_PATH)
    portfolio = pd.read_csv(SCORED_PORTFOLIO_PATH)
    sample_row = portfolio.sort_values("churn_probability", ascending=False).iloc[0].to_dict()

    exp = predictor.explain_single(sample_row, top_k=6)
    assert 0.0 <= exp["churn_probability"] <= 1.0
    assert exp["risk_tier"] in ("Low", "Medium", "High")
    assert len(exp["top_drivers"]) == 6
    assert "recommended_action" in exp["recommendation"]

    batch = predictor.score_batch(portfolio.head(15))
    assert len(batch) == 15
    assert batch["churn_probability"].between(0.0, 1.0).all()
    assert batch["annual_revenue_at_risk"].ge(0.0).all()


def test_recommendations_and_roi_simulator() -> None:
    high_risk_billing = {
        "company_name": "Apex Fiber",
        "segment": "Mid-Market",
        "service_type": "Broadband Fiber",
        "plan_tier": "Premium",
        "contract_type": "Month-to-month",
        "annual_revenue": 18000.0,
        "monthly_charges": 1500.0,
        "payment_failures_90d": 3,
        "autopay_enabled": 0,
        "health_score": 42.0,
        "nps_score": 4.0,
        "support_tickets_90d": 1,
    }
    rec = recommend_for_customer(high_risk_billing, churn_probability=0.82)
    assert rec["primary_key"] == "billing_recovery"
    assert rec["urgency"] == "24h"
    assert rec["expected_arr_saved"] > 0

    sim = simulate_portfolio_roi(arr_at_risk_total=100_000.0, targeted_count=20, avg_cost_per_account=400.0, save_rate_pct=35.0)
    assert sim["total_cost"] == 8000.0
    assert sim["arr_saved"] == 35000.0
    assert sim["net_gain"] == 27000.0


def test_monitoring_psi_drift_and_profit_curve() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(50, 10, 1000)
    same = rng.normal(50, 10, 1000)
    shifted = rng.normal(68, 10, 1000)

    assert compute_psi(ref, same) < 0.10
    assert psi_status(compute_psi(ref, same)) == "Healthy"
    assert compute_psi(ref, shifted) > 0.25
    assert psi_status(compute_psi(ref, shifted)) == "Alert"

    baseline = json.loads(DRIFT_BASELINE_PATH.read_text(encoding="utf-8"))
    portfolio = pd.read_csv(SCORED_PORTFOLIO_PATH).tail(400)
    d_df, summary = evaluate_drift(baseline, portfolio, portfolio["churn_probability"].values, drift_multiplier=0.9)
    assert summary["max_psi"] > 0.20
    assert not d_df.empty

    curve = compute_threshold_profit_curve(
        portfolio["churned"].values,
        portfolio["churn_probability"].values,
        portfolio["annual_revenue"].values,
    )
    assert len(curve) == 31
    assert "net_profit" in curve.columns
