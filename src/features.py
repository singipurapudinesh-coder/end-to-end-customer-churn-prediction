"""Stateless domain feature engineering and scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    BINARY_FEATURES,
    ENGINEERED_FEATURES,
    FEATURE_LABELS,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORIES,
    ORDINAL_FEATURES,
)

RAW_MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-engineered churn features & missingness indicators without data leakage.

    All calculations are row-wise and stateless so fitting on train and transforming
    validation/test/production inputs cannot leak distribution statistics.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "ChurnFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_MODEL_FEATURES)

        # Ensure numeric coercion safely for user CSV uploads
        for col in NUMERIC_FEATURES + BINARY_FEATURES:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in ORDINAL_FEATURES + NOMINAL_FEATURES:
            if col not in df.columns:
                df[col] = "Unknown"
            df[col] = df[col].astype(object)

        # Explicit missingness indicator flags before imputation
        df["nps_score_missing"] = df["nps_score"].isna().astype(float)
        df["usage_index_missing"] = df["avg_monthly_usage_index"].isna().astype(float)
        df["total_charges_missing"] = df["total_charges"].isna().astype(float)

        # Safe temporary numerators/denominators for row-wise ratios
        tenure = df["tenure_months"].fillna(0.0).clip(lower=0.0)
        monthly = df["monthly_charges"].fillna(1.0).clip(lower=1.0)
        usage = df["avg_monthly_usage_index"].fillna(100.0).clip(lower=0.0)
        tickets = df["support_tickets_90d"].fillna(0.0).clip(lower=0.0)
        failures = df["payment_failures_90d"].fillna(0.0).clip(lower=0.0)
        util = df["seat_utilization_pct"].fillna(50.0).clip(0.0, 100.0)
        login_days = df["days_since_last_login"].fillna(7.0).clip(lower=0.0)
        usage_trend = df["usage_trend_3m_pct"].fillna(0.0).clip(-100.0, 100.0)

        df["usage_per_dollar"] = (usage / np.log1p(monthly)).round(4)
        df["tickets_per_month"] = (tickets / 3.0).round(4)
        df["payment_failure_rate"] = (failures / np.maximum(tenure, 1.0).clip(upper=12.0)).round(4)
        # Composite engagement score (higher = healthier engagement)
        login_recency_score = np.clip(100.0 - login_days * 1.4, 0.0, 100.0)
        trend_score = np.clip(50.0 + usage_trend, 0.0, 100.0)
        df["engagement_index"] = (0.40 * util + 0.35 * login_recency_score + 0.25 * trend_score).round(2)
        df["charge_to_tenure_ratio"] = (np.log1p(monthly) / (tenure + 1.0)).round(4)
        df["contract_risk_flag"] = (df["contract_type"] == "Month-to-month").astype(float)
        df["autopay_protection_flag"] = (
            (df["autopay_enabled"].fillna(0) == 1) & (df["contract_type"] != "Month-to-month")
        ).astype(float)

        return df


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer fit ONLY on training data."""
    all_num = NUMERIC_FEATURES + BINARY_FEATURES + ENGINEERED_FEATURES
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    ord_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    nom_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), all_num),
            ("ord", ord_pipe, ORDINAL_FEATURES),
            ("nom", nom_pipe, NOMINAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_parent_feature(transformed_name: str) -> str:
    """Map an encoded feature name back to its parent business feature name."""
    for nom in NOMINAL_FEATURES:
        if transformed_name.startswith(f"{nom}_"):
            return nom
    return transformed_name


def humanize_feature(feature_name: str) -> str:
    """Return a clean UI label for any raw, engineered, or OHE feature."""
    if feature_name in FEATURE_LABELS:
        return FEATURE_LABELS[feature_name]
    for nom in NOMINAL_FEATURES:
        prefix = f"{nom}_"
        if feature_name.startswith(prefix):
            val = feature_name[len(prefix) :]
            return f"{FEATURE_LABELS.get(nom, nom)}: {val}"
    return feature_name.replace("_", " ").title()
