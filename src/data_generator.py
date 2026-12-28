"""Realistic synthetic data generator for multi-vertical Telecom & Subscription churn.

Generates:
1. raw_customers_dirty.csv - raw staging extract with intentional duplicates, nulls,
   and invalid rows so the ingestion pipeline performs real data quality auditing.
2. Clean customers DataFrame (6,000 accounts observed across Jan-Dec 2026).
3. monthly_billing_history DataFrame (3-month prior trajectory per customer).
4. support_tickets DataFrame (ticket-level operational logs linked by customer_id).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    ALL_MONTHS,
    CONTRACT_TYPES,
    DATA_DIR,
    PAYMENT_METHODS,
    PLAN_TIERS,
    RANDOM_SEED,
    RAW_CSV_PATH,
    REGIONS,
    SEGMENTS,
    SERVICE_TYPES,
    ensure_dirs,
)

# Realistic account naming pools (Telecom / Banking / OTT / SaaS inspired)
_ENTERPRISE_PREFIXES = [
    "Bharti", "Vanguard", "Meridian", "Apex", "Summit", "Vertex", "Horizon",
    "Sterling", "Solstice", "NexGen", "Reliant", "Pacific", "Atlas", "Cobalt",
    "OmniTech", "Veloce", "Helios", "Kestrel", "Prism", "Orion", "Aether",
    "Caliber", "Pinnacle", "Aurora", "Verve", "Quantum", "Synergy", "Keystone",
]
_ENTERPRISE_SUFFIXES = [
    "Telecom Group", "Enterprises", "Financial Corp", "Global Systems",
    "Cloud Labs", "Digital Holdings", "Networks Ltd", "Media Pvt Ltd",
    "Capital Partners", "Solutions Inc", "Analytics Group", "Connect Corp",
]
_MID_NAMES = [
    "Crescent", "Redwood", "Bluewave", "MetroLink", "Starlight", "Harbor",
    "Silverline", "Bridgeway", "Ironclad", "CloudPeak", "SignalCore", "Nova",
    "Civic", "ClearPath", "BrightGrid", "Pulse", "SwiftPay", "StreamOne",
    "PrimeEdge", "SparkNet", "FinEdge", "UrbanFiber", "TrueNorth", "WaveLab",
]
_SMB_FIRST = [
    "Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Kabir", "Meera",
    "Daniel", "Sophia", "Liam", "Maya", "Arjun", "Kavya", "Ethan", "Zoya",
    "Noah", "Isha", "Lucas", "Diya", "Siddharth", "Elena", "Marcus", "Tanya",
]
_SMB_LAST = [
    "Sharma", "Patel", "Verma", "Nair", "Kapoor", "Iyer", "Reddy", "Mehta",
    "Chen", "Brooks", "Garcia", "Rivera", "Singh", "Rao", "Das", "Joshi",
    "Kim", "Carter", "Bennett", "Malhotra", "Bose", "Kulkarni", "Gupta", "Shah",
]

_TICKET_CATEGORIES = [
    "Billing & Invoice",
    "Network / Downtime",
    "Onboarding & Setup",
    "Feature / Plan Issue",
    "Account Access",
    "Speed / Quality Drop",
]


def _month_offset(ym: str, delta_months: int) -> str:
    year, month = map(int, ym.split("-"))
    total = (year * 12 + (month - 1)) + delta_months
    new_year = total // 12
    new_month = (total % 12) + 1
    return f"{new_year:04d}-{new_month:02d}"


def _generate_company_names(rng: np.random.Generator, segments: np.ndarray) -> list[str]:
    names: list[str] = []
    for i, seg in enumerate(segments):
        if seg == "Enterprise":
            p = _ENTERPRISE_PREFIXES[int(rng.integers(0, len(_ENTERPRISE_PREFIXES)))]
            s = _ENTERPRISE_SUFFIXES[int(rng.integers(0, len(_ENTERPRISE_SUFFIXES)))]
            names.append(f"{p} {s}")
        elif seg == "Mid-Market":
            m = _MID_NAMES[int(rng.integers(0, len(_MID_NAMES)))]
            names.append(f"{m} {['Digital', 'Services', 'Tech', 'Media', 'Systems'][i % 5]}")
        else:
            fn = _SMB_FIRST[int(rng.integers(0, len(_SMB_FIRST)))]
            ln = _SMB_LAST[int(rng.integers(0, len(_SMB_LAST)))]
            suffix = " Studios" if i % 4 == 0 else (" Mart" if i % 7 == 0 else "")
            names.append(f"{fn} {ln}{suffix}")
    return names


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25, 25)))


def generate_datasets(
    n_customers: int = 6000,
    seed: int = RANDOM_SEED,
    save_raw_csv: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate clean customer table, monthly billing history, and support tickets.

    Also writes raw_customers_dirty.csv with a small, realistic set of anomalies
    (duplicates, invalid negative charges, out-of-range health scores, null targets).
    """
    rng = np.random.default_rng(seed)

    # Balanced across all 12 months of 2026 (~500 observations per month)
    ref_months = np.repeat(ALL_MONTHS, n_customers // len(ALL_MONTHS))
    if len(ref_months) < n_customers:
        extra = rng.choice(ALL_MONTHS, size=n_customers - len(ref_months), replace=True)
        ref_months = np.concatenate([ref_months, extra])
    rng.shuffle(ref_months)
    month_idx = np.array([ALL_MONTHS.index(m) for m in ref_months])  # 0..11

    customer_ids = [f"CUST-{10001 + i}" for i in range(n_customers)]

    segments = rng.choice(SEGMENTS, size=n_customers, p=[0.16, 0.34, 0.50])
    service_types = rng.choice(SERVICE_TYPES, size=n_customers, p=[0.26, 0.22, 0.19, 0.16, 0.17])
    regions = rng.choice(REGIONS, size=n_customers, p=[0.28, 0.19, 0.21, 0.15, 0.17])
    plan_tiers = rng.choice(PLAN_TIERS, size=n_customers, p=[0.25, 0.37, 0.25, 0.13])

    # Contract distribution depends on segment (Enterprise prefers longer terms)
    contract_types = np.empty(n_customers, dtype=object)
    for i, seg in enumerate(segments):
        if seg == "Enterprise":
            contract_types[i] = rng.choice(CONTRACT_TYPES, p=[0.22, 0.42, 0.36])
        elif seg == "Mid-Market":
            contract_types[i] = rng.choice(CONTRACT_TYPES, p=[0.42, 0.36, 0.22])
        else:
            contract_types[i] = rng.choice(CONTRACT_TYPES, p=[0.66, 0.22, 0.12])

    # Payment methods (slightly higher manual risk for SMB & Telecom)
    payment_methods = np.empty(n_customers, dtype=object)
    for i, seg in enumerate(segments):
        if seg == "Enterprise":
            payment_methods[i] = rng.choice(PAYMENT_METHODS, p=[0.12, 0.38, 0.34, 0.16])
        elif seg == "Mid-Market":
            payment_methods[i] = rng.choice(PAYMENT_METHODS, p=[0.28, 0.34, 0.20, 0.18])
        else:
            payment_methods[i] = rng.choice(PAYMENT_METHODS, p=[0.36, 0.22, 0.12, 0.30])

    autopay_enabled = np.where(payment_methods == "Manual Invoice / Cash", 0, 1).astype(int)
    # Small fraction of card/debit users still disable autopay
    flip_off = (autopay_enabled == 1) & (rng.random(n_customers) < 0.08)
    autopay_enabled[flip_off] = 0

    # Tenure (months): right-skewed, longer for annual/2yr contracts and Enterprise
    base_tenure = np.where(
        contract_types == "Two year",
        rng.gamma(shape=4.8, scale=6.2, size=n_customers),
        np.where(
            contract_types == "One year",
            rng.gamma(shape=3.2, scale=5.5, size=n_customers),
            rng.gamma(shape=1.8, scale=4.8, size=n_customers),
        ),
    )
    tenure_months = np.clip(np.round(base_tenure), 0, 60).astype(int)
    # Inject ~1.2% brand-new tenure=0 accounts
    new_mask = rng.random(n_customers) < 0.012
    tenure_months[new_mask] = 0
    signup_months = [_month_offset(ref_months[i], -int(tenure_months[i])) for i in range(n_customers)]

    # Monthly charges ($) scaled realistically by segment & plan tier
    tier_mult = np.select(
        [plan_tiers == "Basic", plan_tiers == "Standard", plan_tiers == "Premium", plan_tiers == "Ultra"],
        [0.65, 1.0, 1.45, 2.05],
    )
    seg_base = np.select(
        [segments == "Enterprise", segments == "Mid-Market", segments == "SMB"],
        [5200.0, 920.0, 72.0],
    )
    service_mult = np.select(
        [
            service_types == "Cloud Subscription",
            service_types == "Digital Banking",
            service_types == "Broadband Fiber",
            service_types == "Telecom Mobile",
            service_types == "OTT Streaming",
        ],
        [1.18, 1.08, 0.96, 0.88, 0.72],
    )
    charge_noise = rng.lognormal(mean=0.0, sigma=0.22, size=n_customers)
    monthly_charges = np.round(np.clip(seg_base * tier_mult * service_mult * charge_noise, 9.99, 18500.0), 2)
    annual_revenue = np.round(monthly_charges * 12.0, 2)

    # Mild realistic temporal covariate drift in late Q4 (Nov-Dec: higher price pressure & ticket volume)
    late_q4 = np.isin(month_idx, [10, 11])
    price_inc_prob = np.where(late_q4, 0.31, np.where(month_idx >= 7, 0.24, 0.16))
    price_increase_last_6m = (rng.random(n_customers) < price_inc_prob).astype(int)

    # Add-ons & multi-product bundles
    addon_prob = np.where(segments == "Enterprise", 0.62, np.where(segments == "Mid-Market", 0.44, 0.28))
    tech_support_addon = (rng.random(n_customers) < addon_prob).astype(int)
    security_backup_addon = (rng.random(n_customers) < (addon_prob * 0.9)).astype(int)
    multi_product_count = np.clip(
        1 + tech_support_addon + security_backup_addon + rng.binomial(1, 0.32, size=n_customers),
        1,
        4,
    )

    # Underlying latent account distress factor (creates realistic correlated telemetry)
    # Note: NOT deterministic — significant idiosyncratic noise remains so AUC sits in ~0.85-0.90
    distress = (
        0.55 * (contract_types == "Month-to-month").astype(float)
        - 0.45 * (contract_types == "Two year").astype(float)
        - 0.024 * np.minimum(tenure_months, 36)
        + 0.42 * (1 - autopay_enabled)
        + 0.32 * price_increase_last_6m
        - 0.22 * tech_support_addon
        - 0.18 * (multi_product_count - 1)
        + np.where(late_q4, 0.14, 0.0)
        + rng.normal(0.0, 0.95, size=n_customers)
    )

    # Behavioral telemetry conditioned partially on distress + measurement noise
    health_score = np.round(np.clip(73.0 - 11.5 * distress + rng.normal(0, 12.0, n_customers), 5.0, 100.0), 1)
    nps_score = np.round(np.clip(7.4 - 1.15 * distress + rng.normal(0, 1.8, n_customers), 0.0, 10.0), 0)
    seat_utilization_pct = np.round(
        np.clip(69.0 - 10.0 * distress + rng.normal(0, 16.0, n_customers), 6.0, 100.0), 1
    )
    usage_trend_3m_pct = np.round(
        np.clip(4.0 - 12.5 * distress + rng.normal(0, 16.0, n_customers), -72.0, 55.0), 1
    )
    avg_monthly_usage_index = np.round(
        np.clip(102.0 - 13.0 * distress + 16.0 * (tier_mult - 1.0) + rng.normal(0, 26.0, n_customers), 8.0, 220.0),
        1,
    )
    days_since_last_login = np.round(
        np.clip(np.exp(1.6 + 0.45 * distress + rng.normal(0, 0.72, n_customers)), 0, 90)
    ).astype(int)

    ticket_rate = np.exp(0.38 + 0.44 * distress + np.where(late_q4, 0.12, 0.0) + rng.normal(0, 0.38, n_customers))
    support_tickets_90d = np.clip(rng.poisson(np.clip(ticket_rate, 0.1, 8.0)), 0, 16).astype(int)
    avg_resolution_hours = np.round(
        np.clip(14.0 + 5.5 * np.maximum(distress, -0.5) + 1.8 * support_tickets_90d + rng.gamma(2.2, 4.0, n_customers), 1.0, 120.0),
        1,
    )

    fail_prob = _sigmoid(-2.45 + 0.75 * distress + 0.85 * (1 - autopay_enabled))
    payment_failures_90d = np.clip(rng.binomial(4, fail_prob), 0, 5).astype(int)

    days_to_renewal = np.where(
        contract_types == "Month-to-month",
        rng.integers(1, 32, size=n_customers),
        np.where(
            contract_types == "One year",
            rng.integers(10, 365, size=n_customers),
            rng.integers(25, 365, size=n_customers),
        ),
    ).astype(int)

    # Total charges with realistic jitter; leave null for brand-new tenure=0 accounts
    total_charges = np.round(
        monthly_charges * np.maximum(tenure_months, 1) * rng.uniform(0.92, 1.04, n_customers),
        2,
    )

    # Seasonal wave (slight peak around Aug-Sep / Q3 renewals, matching realistic SaaS/telecom cycle)
    seasonal_effect = 0.22 * np.sin((month_idx - 3) * (2.0 * np.pi / 12.0))

    # True churn log-odds — calibrated to ~22-24% overall churn rate and realistic AUC (~0.87)
    raw_logit = (
        -1.52
        + 0.78 * (contract_types == "Month-to-month").astype(float)
        - 0.68 * (contract_types == "Two year").astype(float)
        - 0.032 * np.minimum(tenure_months, 42)
        - 0.044 * (health_score - 65.0)
        - 0.21 * (nps_score - 6.8)
        - 0.022 * (usage_trend_3m_pct)
        - 0.015 * (seat_utilization_pct - 62.0)
        + 0.019 * (days_since_last_login - 8.0)
        + 0.20 * support_tickets_90d
        + 0.011 * (avg_resolution_hours - 22.0)
        + 0.56 * payment_failures_90d
        + 0.42 * price_increase_last_6m
        + 0.34 * (1 - autopay_enabled)
        - 0.28 * tech_support_addon
        - 0.20 * (multi_product_count - 1)
        + 0.26 * (service_types == "OTT Streaming").astype(float)
        + 0.14 * (service_types == "Telecom Mobile").astype(float)
        - 0.24 * (service_types == "Digital Banking").astype(float)
        + 0.22 * (days_to_renewal <= 45).astype(float)
        + 0.14 * (segments == "SMB").astype(float)
        - 0.16 * (segments == "Enterprise").astype(float)
        + seasonal_effect
        + rng.normal(0.0, 0.52, size=n_customers)  # irreducible real-world uncertainty
    )

    # Center intercept to hit ~23% overall churn rate cleanly
    probs_raw = _sigmoid(raw_logit)
    shift = 0.0
    for _ in range(15):
        p_mean = _sigmoid(raw_logit + shift).mean()
        shift += (0.23 - p_mean) * 3.8
    churn_probs_true = _sigmoid(raw_logit + shift)
    churned = (rng.random(n_customers) < churn_probs_true).astype(int)

    company_names = _generate_company_names(rng, segments)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "company_name": company_names,
            "segment": segments,
            "service_type": service_types,
            "plan_tier": plan_tiers,
            "region": regions,
            "contract_type": contract_types,
            "payment_method": payment_methods,
            "autopay_enabled": autopay_enabled,
            "signup_month": signup_months,
            "reference_month": ref_months,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "annual_revenue": annual_revenue,
            "total_charges": total_charges,
            "health_score": health_score,
            "nps_score": nps_score,
            "seat_utilization_pct": seat_utilization_pct,
            "avg_monthly_usage_index": avg_monthly_usage_index,
            "usage_trend_3m_pct": usage_trend_3m_pct,
            "days_since_last_login": days_since_last_login,
            "support_tickets_90d": support_tickets_90d,
            "avg_resolution_hours": avg_resolution_hours,
            "payment_failures_90d": payment_failures_90d,
            "days_to_renewal": days_to_renewal,
            "tech_support_addon": tech_support_addon,
            "security_backup_addon": security_backup_addon,
            "multi_product_count": multi_product_count,
            "price_increase_last_6m": price_increase_last_6m,
            "churned": churned,
        }
    )

    # Inject realistic missingness (handled inside sklearn pipeline after split!)
    df.loc[df["tenure_months"] == 0, "total_charges"] = np.nan
    nps_miss_idx = rng.choice(n_customers, size=int(n_customers * 0.036), replace=False)
    df.loc[nps_miss_idx, "nps_score"] = np.nan
    usage_miss_idx = rng.choice(n_customers, size=int(n_customers * 0.025), replace=False)
    df.loc[usage_miss_idx, "avg_monthly_usage_index"] = np.nan

    # Save dirty raw extract for genuine ingestion auditing
    if save_raw_csv:
        ensure_dirs()
        dirty = df.copy()
        dirty["churned"] = dirty["churned"].astype(float)
        # 18 duplicate records
        dups = dirty.sample(n=18, random_state=seed)
        # 6 negative monthly charges
        neg_idx = dirty.sample(n=6, random_state=seed + 1).index
        dirty.loc[neg_idx, "monthly_charges"] = -dirty.loc[neg_idx, "monthly_charges"].abs()
        # 4 out-of-range health scores
        hs_idx = dirty.sample(n=4, random_state=seed + 2).index
        dirty.loc[hs_idx, "health_score"] = 128.5
        # 4 null targets
        null_y_idx = dirty.sample(n=4, random_state=seed + 3).index
        dirty.loc[null_y_idx, "churned"] = np.nan
        raw_out = pd.concat([dirty, dups], ignore_index=True)
        raw_out.to_csv(RAW_CSV_PATH, index=False)

    # Build 3-month prior billing/usage history per customer (18,000 rows)
    billing_records = []
    # Vectorized expansion for speed
    for lag in (2, 1, 0):
        months_col = [_month_offset(m, -lag) for m in df["reference_month"].values]
        trend_frac = df["usage_trend_3m_pct"].values / 100.0
        # Earlier months had higher usage if trend is negative
        back_factor = np.clip(1.0 - trend_frac * (lag / 2.0), 0.35, 2.1)
        base_usage = df["avg_monthly_usage_index"].fillna(100.0).values
        usage_hist = np.round(np.clip(base_usage * back_factor + rng.normal(0, 5.0, n_customers), 5.0, 260.0), 1)
        health_back = np.clip(
            df["health_score"].values - (lag * trend_frac * 18.0) + rng.normal(0, 3.0, n_customers),
            5.0,
            100.0,
        )
        health_hist = np.round(health_back, 1)
        bill_hist = np.round(df["monthly_charges"].values * rng.uniform(0.97, 1.03, n_customers), 2)
        active_days = np.clip(
            np.round(28.0 - (df["days_since_last_login"].values * (1.0 - lag * 0.25) * 0.45) + rng.normal(0, 3.0, n_customers)),
            1,
            30,
        ).astype(int)

        fail_flag = (df["payment_failures_90d"].values > lag) & (rng.random(n_customers) < 0.72)
        delay_flag = (~fail_flag) & (df["autopay_enabled"].values == 0) & (rng.random(n_customers) < 0.14)
        pay_status = np.where(fail_flag, "Failed", np.where(delay_flag, "Delayed", "Paid"))

        billing_records.append(
            pd.DataFrame(
                {
                    "customer_id": df["customer_id"].values,
                    "billing_month": months_col,
                    "monthly_bill": bill_hist,
                    "usage_index": usage_hist,
                    "health_score": health_hist,
                    "active_days": active_days,
                    "payment_status": pay_status,
                }
            )
        )
    billing_df = pd.concat(billing_records, ignore_index=True)

    # Build individual support tickets table linked to customers
    ticket_rows = []
    t_counter = 1
    for cid, ref_m, n_tix, res_h, hs in zip(
        df["customer_id"].values,
        df["reference_month"].values,
        df["support_tickets_90d"].values,
        df["avg_resolution_hours"].values,
        df["health_score"].values,
    ):
        for _ in range(int(n_tix)):
            lag = int(rng.integers(0, 3))
            sev_p = [0.22, 0.34, 0.29, 0.15] if hs < 55 else [0.46, 0.36, 0.14, 0.04]
            sev = str(rng.choice(["Low", "Medium", "High", "Critical"], p=sev_p))
            cat = str(rng.choice(_TICKET_CATEGORIES))
            t_res = float(np.round(np.clip(res_h * rng.uniform(0.45, 1.65), 0.5, 140.0), 1))
            fcr = int(rng.random() < (0.42 if sev in ("High", "Critical") else 0.78))
            csat_mean = 2.6 if sev in ("High", "Critical") else 4.1
            csat = int(np.clip(np.round(rng.normal(csat_mean, 0.9)), 1, 5))
            ticket_rows.append(
                {
                    "ticket_id": f"TKT-{t_counter:06d}",
                    "customer_id": cid,
                    "created_month": _month_offset(str(ref_m), -lag),
                    "category": cat,
                    "severity": sev,
                    "resolution_hours": t_res,
                    "resolved_first_contact": fcr,
                    "csat_score": csat,
                }
            )
            t_counter += 1
    tickets_df = pd.DataFrame(ticket_rows)

    return df, billing_df, tickets_df


def audit_and_clean_raw_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate schema, drop exact duplicates, remove invalid rows, and audit missingness."""
    initial_rows = int(len(raw_df))
    audit: dict = {
        "initial_rows": initial_rows,
        "columns": int(raw_df.shape[1]),
    }

    # Missingness snapshot BEFORE dropping/imputing
    null_counts = raw_df.isna().sum()
    audit["missing_before"] = {
        col: {"count": int(cnt), "pct": round(float(cnt / max(initial_rows, 1) * 100.0), 2)}
        for col, cnt in null_counts.items()
        if int(cnt) > 0
    }

    df = raw_df.copy()

    # 1. Drop exact duplicate rows / duplicate customer_ids
    dup_mask = df.duplicated(subset=["customer_id"], keep="first")
    audit["duplicates_dropped"] = int(dup_mask.sum())
    df = df.loc[~dup_mask].copy()

    # 2. Drop rows missing target label
    null_target_mask = df["churned"].isna()
    audit["null_target_dropped"] = int(null_target_mask.sum())
    df = df.loc[~null_target_mask].copy()

    # 3. Drop rows violating numeric domain invariants (negative charges, health_score outside 0-100)
    invalid_charges = (df["monthly_charges"] <= 0) | df["monthly_charges"].isna()
    invalid_health = (df["health_score"] < 0) | (df["health_score"] > 100) | df["health_score"].isna()
    invalid_mask = invalid_charges | invalid_health
    audit["invalid_monthly_charges_dropped"] = int(invalid_charges.sum())
    audit["invalid_health_score_dropped"] = int((invalid_health & ~invalid_charges).sum())
    df = df.loc[~invalid_mask].copy()

    df["churned"] = df["churned"].astype(int)
    df["annual_revenue"] = (df["monthly_charges"] * 12.0).round(2)

    audit["clean_rows"] = int(len(df))
    audit["rows_removed_total"] = int(initial_rows - len(df))
    audit["churn_rate_pct"] = round(float(df["churned"].mean() * 100.0), 2)
    audit["imputation_notes"] = {
        "nps_score": "Median imputed inside sklearn ColumnTransformer (fit on train only) + missingness indicator flag.",
        "avg_monthly_usage_index": "Median imputed inside sklearn ColumnTransformer (fit on train only) + missingness indicator flag.",
        "total_charges": "Median imputed inside sklearn ColumnTransformer (tenure=0 new signups) + missingness indicator flag.",
    }
    audit["output_csv"] = str(RAW_CSV_PATH.relative_to(DATA_DIR.parent))

    return df.reset_index(drop=True), audit
