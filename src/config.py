"""Central configuration, constants, schema definitions, and design tokens."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SQL_DIR = PROJECT_ROOT / "sql"

RAW_CSV_PATH = DATA_DIR / "raw_customers_dirty.csv"
CLEAN_CSV_PATH = DATA_DIR / "customers_clean.csv"
DB_PATH = DATA_DIR / "churn_analytics.db"
SCHEMA_SQL_PATH = SQL_DIR / "schema.sql"
ANALYTICS_SQL_PATH = SQL_DIR / "analytics_queries.sql"

# Serialized ML & monitoring artifacts
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "churn_model_bundle.joblib"
MODEL_METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
DATA_QUALITY_PATH = ARTIFACTS_DIR / "data_quality_report.json"
DRIFT_BASELINE_PATH = ARTIFACTS_DIR / "drift_baseline.json"
GLOBAL_IMPORTANCE_PATH = ARTIFACTS_DIR / "global_importance.json"
TEST_PREDICTIONS_PATH = ARTIFACTS_DIR / "test_predictions.csv"
SCORED_PORTFOLIO_PATH = ARTIFACTS_DIR / "scored_portfolio.csv"

RANDOM_SEED = 42

# Chronological split boundaries (inclusive YYYY-MM)
TRAIN_MONTHS = [f"2026-{m:02d}" for m in range(1, 9)]   # Jan-Aug 2026
VAL_MONTHS = ["2026-09", "2026-10"]                     # Sep-Oct 2026
TEST_MONTHS = ["2026-11", "2026-12"]                    # Nov-Dec 2026
ALL_MONTHS = TRAIN_MONTHS + VAL_MONTHS + TEST_MONTHS

# Feature taxonomy (strictly pre-outcome features only)
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "health_score",
    "nps_score",
    "seat_utilization_pct",
    "avg_monthly_usage_index",
    "usage_trend_3m_pct",
    "days_since_last_login",
    "support_tickets_90d",
    "avg_resolution_hours",
    "payment_failures_90d",
    "days_to_renewal",
    "multi_product_count",
]

BINARY_FEATURES = [
    "autopay_enabled",
    "tech_support_addon",
    "security_backup_addon",
    "price_increase_last_6m",
]

ORDINAL_FEATURES = [
    "plan_tier",
    "contract_type",
]

ORDINAL_CATEGORIES = [
    ["Basic", "Standard", "Premium", "Ultra"],
    ["Month-to-month", "One year", "Two year"],
]

NOMINAL_FEATURES = [
    "segment",
    "service_type",
    "payment_method",
    "region",
]

ENGINEERED_FEATURES = [
    "usage_per_dollar",
    "tickets_per_month",
    "payment_failure_rate",
    "engagement_index",
    "charge_to_tenure_ratio",
    "contract_risk_flag",
    "autopay_protection_flag",
    "nps_score_missing",
    "usage_index_missing",
    "total_charges_missing",
]

TARGET_COL = "churned"

SEGMENTS = ["Enterprise", "Mid-Market", "SMB"]
SERVICE_TYPES = [
    "Telecom Mobile",
    "Broadband Fiber",
    "OTT Streaming",
    "Digital Banking",
    "Cloud Subscription",
]
PLAN_TIERS = ["Basic", "Standard", "Premium", "Ultra"]
CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHODS = [
    "UPI / Auto-Pay",
    "Credit Card Auto-Pay",
    "Bank Debit",
    "Manual Invoice / Cash",
]
REGIONS = ["Metro", "North", "South", "East", "West"]

# Default risk tier thresholds
RISK_HIGH_THRESHOLD = 0.60
RISK_MEDIUM_THRESHOLD = 0.30

# Retention business economics (for threshold optimization & ROI simulation)
DEFAULT_RETENTION_OFFER_COST_PCT = 0.12   # 12% of ARR equivalent incentive/CSM effort
DEFAULT_RETENTION_MIN_COST = 45.0         # minimum outreach cost ($)
DEFAULT_RETENTION_MAX_COST = 3200.0       # cap per enterprise touch ($)
DEFAULT_SAVE_RATE = 0.35                  # 35% of targeted true churners retained

# Industry benchmarks / human-friendly feature labels
FEATURE_LABELS = {
    "tenure_months": "Tenure (months)",
    "monthly_charges": "Monthly Charges ($)",
    "total_charges": "Total Charges ($)",
    "health_score": "Health Score",
    "nps_score": "NPS Score (0-10)",
    "seat_utilization_pct": "Plan / Seat Utilization (%)",
    "avg_monthly_usage_index": "Monthly Usage Index",
    "usage_trend_3m_pct": "3M Usage Trend (%)",
    "days_since_last_login": "Days Since Last Login",
    "support_tickets_90d": "Support Tickets (90d)",
    "avg_resolution_hours": "Avg Resolution Time (hrs)",
    "payment_failures_90d": "Payment Failures (90d)",
    "days_to_renewal": "Days to Renewal",
    "multi_product_count": "Bundled Products",
    "autopay_enabled": "Auto-Pay Enabled",
    "tech_support_addon": "Priority Tech Support",
    "security_backup_addon": "Security / Add-On Pack",
    "price_increase_last_6m": "Recent Price Increase",
    "plan_tier": "Plan Tier",
    "contract_type": "Contract Type",
    "segment": "Segment",
    "service_type": "Service Vertical",
    "payment_method": "Payment Method",
    "region": "Region",
    "usage_per_dollar": "Usage per Dollar",
    "tickets_per_month": "Tickets per Month",
    "payment_failure_rate": "Payment Failure Rate",
    "engagement_index": "Engagement Index",
    "charge_to_tenure_ratio": "Price-to-Tenure Ratio",
    "contract_risk_flag": "Month-to-Month Risk Flag",
    "autopay_protection_flag": "Auto-Pay Protection",
    "nps_score_missing": "NPS Missing Flag",
    "usage_index_missing": "Usage Missing Flag",
    "total_charges_missing": "Total Charges Missing Flag",
}

# Clean light-mode SaaS palette inspired by Lucidly Churn Detector
COLORS = {
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "surface_muted": "#F1F5F9",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#64748B",
    "primary": "#2563EB",      # Royal Blue CTA
    "primary_soft": "#EFF6FF",
    "accent": "#7C3AED",       # Violet AI / Explain Drivers
    "accent_soft": "#F5F3FF",
    "danger": "#EF4444",       # High Risk / Churn
    "danger_soft": "#FEF2F2",
    "danger_border": "#FECACA",
    "warning": "#F59E0B",      # Medium Risk
    "warning_soft": "#FFFBEB",
    "success": "#10B981",      # Low Risk / Retained
    "success_soft": "#ECFDF5",
    "grid": "#E2E8F0",
}

RISK_COLORS = {
    "High": COLORS["danger"],
    "Medium": COLORS["warning"],
    "Low": COLORS["success"],
}

def ensure_dirs() -> None:
    """Create project runtime directories if they do not exist."""
    for directory in (DATA_DIR, ARTIFACTS_DIR, SQL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
