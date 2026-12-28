"""Model performance monitoring, data drift (PSI / KS-test), and profit threshold analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

from src.config import (
    DEFAULT_RETENTION_MAX_COST,
    DEFAULT_RETENTION_MIN_COST,
    DEFAULT_RETENTION_OFFER_COST_PCT,
    DEFAULT_SAVE_RATE,
)

MONITORED_FEATURES = [
    "health_score",
    "nps_score",
    "monthly_charges",
    "tenure_months",
    "seat_utilization_pct",
    "usage_trend_3m_pct",
    "days_since_last_login",
    "support_tickets_90d",
    "payment_failures_90d",
    "avg_resolution_hours",
]


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 20 or len(cur) < 20:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Low-cardinality numeric (e.g., payment_failures_90d) -> distinct buckets
        vals = np.unique(np.concatenate([ref, cur]))
        ref_counts = np.array([(ref == v).sum() for v in vals], dtype=float)
        cur_counts = np.array([(cur == v).sum() for v in vals], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1.0), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1.0), eps, 1.0)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 4)


def psi_status(psi: float) -> str:
    """Standard industry PSI health classification."""
    if psi >= 0.25:
        return "Alert"
    if psi >= 0.10:
        return "Warning"
    return "Healthy"


def build_drift_baseline(ref_df: pd.DataFrame, ref_probs: np.ndarray) -> dict:
    """Store compact reference quantiles/stats from training split for drift monitoring."""
    features_baseline = {}
    for col in MONITORED_FEATURES:
        vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().values
        features_baseline[col] = {
            "mean": round(float(np.mean(vals)), 3),
            "std": round(float(np.std(vals)), 3),
            "median": round(float(np.median(vals)), 3),
            "p10": round(float(np.quantile(vals, 0.10)), 3),
            "p90": round(float(np.quantile(vals, 0.90)), 3),
            "sample": np.round(vals[: min(len(vals), 1500)], 3).tolist(),
        }

    p = np.asarray(ref_probs, dtype=float)
    return {
        "features": features_baseline,
        "prediction_prob": {
            "mean": round(float(np.mean(p)), 4),
            "std": round(float(np.std(p)), 4),
            "p90": round(float(np.quantile(p, 0.90)), 4),
            "sample": np.round(p[: min(len(p), 1500)], 4).tolist(),
        },
        "reference_size": int(len(ref_df)),
    }


def evaluate_drift(
    baseline: dict,
    current_df: pd.DataFrame,
    current_probs: np.ndarray | None = None,
    drift_multiplier: float = 0.0,
) -> tuple[pd.DataFrame, dict]:
    """Compare current cohort against reference baseline via PSI & two-sample KS test.

    Optionally applies a synthetic drift shift (drift_multiplier > 0) for interactive
    monitoring stress-tests in the UI.
    """
    rows = []
    for col, ref_info in baseline["features"].items():
        ref_vals = np.asarray(ref_info["sample"], dtype=float)
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values.astype(float)

        # Optional synthetic stress-test shift
        if drift_multiplier > 0:
            shift_sign = -1.0 if col in ("health_score", "nps_score", "seat_utilization_pct", "usage_trend_3m_pct") else 1.0
            cur_vals = cur_vals + shift_sign * drift_multiplier * max(ref_info["std"], 0.5)

        psi_val = compute_psi(ref_vals, cur_vals)
        ks_res = stats.ks_2samp(ref_vals, cur_vals) if len(cur_vals) >= 10 else None
        ks_stat = round(float(ks_res.statistic), 4) if ks_res is not None else 0.0
        ks_p = float(ks_res.pvalue) if ks_res is not None else 1.0
        cur_mean = float(np.mean(cur_vals)) if len(cur_vals) else 0.0
        delta_pct = ((cur_mean - ref_info["mean"]) / max(abs(ref_info["mean"]), 1e-6)) * 100.0

        rows.append(
            {
                "feature": col,
                "ref_mean": ref_info["mean"],
                "cur_mean": round(cur_mean, 3),
                "mean_shift_pct": round(delta_pct, 1),
                "psi": psi_val,
                "ks_stat": ks_stat,
                "ks_pvalue": round(ks_p, 4),
                "status": psi_status(psi_val),
            }
        )

    drift_df = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    mean_psi = float(drift_df["psi"].mean()) if not drift_df.empty else 0.0
    max_psi = float(drift_df["psi"].max()) if not drift_df.empty else 0.0
    overall = psi_status(max_psi)

    pred_psi = None
    if current_probs is not None:
        cur_p = np.asarray(current_probs, dtype=float)
        if drift_multiplier > 0:
            cur_p = np.clip(cur_p + 0.08 * drift_multiplier, 0.01, 0.99)
        pred_psi = compute_psi(np.asarray(baseline["prediction_prob"]["sample"], dtype=float), cur_p)

    summary = {
        "mean_psi": round(mean_psi, 4),
        "max_psi": round(max_psi, 4),
        "prediction_psi": pred_psi,
        "features_alert": int((drift_df["status"] == "Alert").sum()),
        "features_warning": int((drift_df["status"] == "Warning").sum()),
        "overall_status": overall,
    }
    return drift_df, summary


def compute_threshold_profit_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    annual_revenues: np.ndarray,
    save_rate: float = DEFAULT_SAVE_RATE,
    offer_cost_pct: float = DEFAULT_RETENTION_OFFER_COST_PCT,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, and net business profit across thresholds."""
    y_t = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    arr = np.asarray(annual_revenues, dtype=float)
    contact_cost = np.clip(arr * offer_cost_pct, DEFAULT_RETENTION_MIN_COST, DEFAULT_RETENTION_MAX_COST)

    thresholds = np.linspace(0.10, 0.85, 31)
    records = []
    for thr in thresholds:
        preds = (p >= thr).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_t, preds, average="binary", zero_division=0)
        tp_mask = (preds == 1) & (y_t == 1)
        fp_mask = (preds == 1) & (y_t == 0)
        arr_saved = float(arr[tp_mask].sum() * save_rate)
        spend = float(contact_cost[tp_mask | fp_mask].sum())
        net_profit = arr_saved - spend
        records.append(
            {
                "threshold": round(float(thr), 3),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "flagged_pct": round(float(preds.mean() * 100.0), 1),
                "arr_saved": round(arr_saved, 2),
                "campaign_spend": round(spend, 2),
                "net_profit": round(net_profit, 2),
            }
        )
    return pd.DataFrame(records)
