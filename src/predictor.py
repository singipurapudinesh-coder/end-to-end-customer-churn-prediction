"""Inference engine for single-customer scoring, SHAP + LR hybrid explanations, and batch scoring."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import (
    GLOBAL_IMPORTANCE_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_METRICS_PATH,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
)
from src.features import RAW_MODEL_FEATURES, get_parent_feature, humanize_feature
from src.recommendations import recommend_for_customer


class ChurnPredictor:
    """Thread-safe wrapper around the serialized Sentinel Hybrid (XGB + LR) bundle."""

    def __init__(self, bundle_path: Path = MODEL_BUNDLE_PATH) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {bundle_path}. Run `python -m src.train` first."
            )
        self.bundle = joblib.load(bundle_path)
        self.model_version: str = self.bundle["model_version"]
        self.champion_name: str = self.bundle["champion_name"]
        self.xgb_pipe = self.bundle["xgb_pipeline"]
        self.lr_pipe = self.bundle["lr_pipeline"]
        self.rf_pipe = self.bundle["rf_pipeline"]
        self.w_xgb: float = float(self.bundle["blend_weight_xgb"])
        self.optimal_f1_threshold: float = float(self.bundle["optimal_f1_threshold"])
        self.optimal_profit_threshold: float = float(self.bundle["optimal_profit_threshold"])
        self._xgb_explainer = shap.TreeExplainer(self.xgb_pipe.named_steps["clf"])

    def risk_tier(
        self,
        prob: float,
        high_thr: float = RISK_HIGH_THRESHOLD,
        med_thr: float = RISK_MEDIUM_THRESHOLD,
    ) -> str:
        if prob >= high_thr:
            return "High"
        if prob >= med_thr:
            return "Medium"
        return "Low"

    def _prepare_df(self, records: pd.DataFrame | dict) -> pd.DataFrame:
        df = pd.DataFrame([records]) if isinstance(records, dict) else records.copy()
        for col in RAW_MODEL_FEATURES:
            if col not in df.columns:
                df[col] = np.nan
        return df[RAW_MODEL_FEATURES]

    def predict_proba_all(self, data: pd.DataFrame | dict) -> dict[str, np.ndarray]:
        X = self._prepare_df(data)
        p_xgb = self.xgb_pipe.predict_proba(X)[:, 1]
        p_lr = self.lr_pipe.predict_proba(X)[:, 1]
        p_rf = self.rf_pipe.predict_proba(X)[:, 1]
        p_hybrid = self.w_xgb * p_xgb + (1.0 - self.w_xgb) * p_lr
        return {
            "hybrid": p_hybrid,
            "xgb": p_xgb,
            "lr": p_lr,
            "rf": p_rf,
        }

    def explain_single(self, customer: dict, top_k: int = 8) -> dict:
        """Score one customer and return hybrid log-odds driver attributions + recommendation."""
        X_one = self._prepare_df(customer)
        probs = self.predict_proba_all(X_one)
        p_hybrid = float(probs["hybrid"][0])
        p_xgb = float(probs["xgb"][0])
        p_lr = float(probs["lr"][0])
        p_rf = float(probs["rf"][0])

        # XGBoost SHAP values
        fe_xgb = self.xgb_pipe.named_steps["fe"]
        pre_xgb = self.xgb_pipe.named_steps["pre"]
        X_fe = fe_xgb.transform(X_one)
        X_tx_xgb = pre_xgb.transform(X_fe)
        names_xgb = list(pre_xgb.get_feature_names_out())
        shap_vals = self._xgb_explainer.shap_values(X_tx_xgb)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_row = shap_vals[0]

        # LR linear log-odds contributions
        pre_lr = self.lr_pipe.named_steps["pre"]
        clf_lr = self.lr_pipe.named_steps["clf"]
        X_tx_lr = pre_lr.transform(X_fe)
        names_lr = list(pre_lr.get_feature_names_out())
        lr_contrib = X_tx_lr[0] * clf_lr.coef_[0]

        # Aggregate to parent business feature
        agg_xgb: dict[str, float] = {}
        for name, val in zip(names_xgb, shap_row):
            parent = get_parent_feature(name)
            agg_xgb[parent] = agg_xgb.get(parent, 0.0) + float(val)

        agg_lr: dict[str, float] = {}
        for name, val in zip(names_lr, lr_contrib):
            parent = get_parent_feature(name)
            agg_lr[parent] = agg_lr.get(parent, 0.0) + float(val)

        drivers = []
        for parent in set(agg_xgb) | set(agg_lr):
            if parent.endswith("_missing"):
                continue
            c_xgb = agg_xgb.get(parent, 0.0)
            c_lr = agg_lr.get(parent, 0.0)
            blended = self.w_xgb * c_xgb + (1.0 - self.w_xgb) * c_lr
            raw_val = customer.get(parent, "")
            drivers.append(
                {
                    "feature": parent,
                    "label": humanize_feature(parent),
                    "value": raw_val,
                    "contribution": round(blended, 4),
                    "xgb_shap": round(c_xgb, 4),
                    "lr_contrib": round(c_lr, 4),
                    "direction": "Increases Risk" if blended > 0 else "Reduces Risk",
                }
            )
        drivers.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        top_drivers = drivers[:top_k]

        # Model agreement confidence score (1 - normalized spread across XGB, LR, RF)
        spread = float(np.std([p_xgb, p_lr, p_rf]))
        confidence = round(float(np.clip(1.0 - spread * 2.2, 0.52, 0.99)) * 100.0, 1)

        arr = float(customer.get("annual_revenue") or (float(customer.get("monthly_charges", 0.0)) * 12.0))
        tier = self.risk_tier(p_hybrid)
        rec = recommend_for_customer({**customer, "annual_revenue": arr}, p_hybrid, top_drivers)

        return {
            "churn_probability": round(p_hybrid, 4),
            "xgb_probability": round(p_xgb, 4),
            "lr_probability": round(p_lr, 4),
            "rf_probability": round(p_rf, 4),
            "confidence_pct": confidence,
            "risk_tier": tier,
            "annual_revenue": round(arr, 2),
            "annual_revenue_at_risk": round(arr * p_hybrid, 2),
            "top_drivers": top_drivers,
            "top_driver": top_drivers[0]["label"] if top_drivers else "Stable Profile",
            "recommendation": rec,
            "model_version": self.model_version,
        }

    def score_batch(
        self,
        df: pd.DataFrame,
        high_thr: float = RISK_HIGH_THRESHOLD,
        med_thr: float = RISK_MEDIUM_THRESHOLD,
    ) -> pd.DataFrame:
        """Score a batch DataFrame and attach probabilities, tiers, ARR at risk, and actions."""
        out = df.copy()
        probs = self.predict_proba_all(out)
        out["churn_probability"] = np.round(probs["hybrid"], 4)
        out["xgb_probability"] = np.round(probs["xgb"], 4)
        out["lr_probability"] = np.round(probs["lr"], 4)
        if "annual_revenue" not in out.columns:
            mc = pd.to_numeric(out.get("monthly_charges", 0.0), errors="coerce").fillna(0.0)
            out["annual_revenue"] = (mc * 12.0).round(2)
        else:
            out["annual_revenue"] = pd.to_numeric(out["annual_revenue"], errors="coerce").fillna(0.0)

        out["risk_tier"] = out["churn_probability"].apply(lambda p: self.risk_tier(p, high_thr, med_thr))
        out["annual_revenue_at_risk"] = (out["annual_revenue"] * out["churn_probability"]).round(2)

        top_drivers, actions = [], []
        for rec in out.to_dict(orient="records"):
            info = recommend_for_customer(rec, rec["churn_probability"])
            if float(rec.get("payment_failures_90d", 0) or 0) >= 1:
                top_drivers.append("Payment Failures")
            elif float(rec.get("health_score", 70) or 70) < 55:
                top_drivers.append("Low Health Score")
            elif str(rec.get("contract_type", "")) == "Month-to-month":
                top_drivers.append("Month-to-Month Contract")
            elif float(rec.get("support_tickets_90d", 0) or 0) >= 3:
                top_drivers.append("Support Friction")
            else:
                top_drivers.append("Engagement / Tenure")
            actions.append(info["recommended_action"])

        out["top_driver"] = top_drivers
        out["recommended_action"] = actions
        return out


def load_metrics_json() -> dict:
    return json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))


def load_global_importance_json() -> dict:
    return json.loads(GLOBAL_IMPORTANCE_PATH.read_text(encoding="utf-8"))
