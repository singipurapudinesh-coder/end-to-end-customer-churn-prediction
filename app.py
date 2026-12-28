"""RetainIQ — End-to-End Customer Churn Prediction System (Streamlit Entrypoint).

Run via:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is importable regardless of working directory
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DATA_QUALITY_PATH,
    DB_PATH,
    GLOBAL_IMPORTANCE_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_METRICS_PATH,
    SCORED_PORTFOLIO_PATH,
)
from src.predictor import ChurnPredictor
from ui.styles import inject_global_css
from ui.views.churn_detector import render_churn_detector
from ui.views.customer_360 import render_customer_360
from ui.views.eda import render_eda
from ui.views.monitoring_view import render_monitoring_view
from ui.views.overview import render_overview
from ui.views.predictor_view import render_predictor_view
from ui.views.retention_view import render_retention_view
from ui.views.sql_studio import render_sql_studio

st.set_page_config(
    page_title="RetainIQ — Customer Churn Prediction System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()

NAV_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("OVERVIEW", [("overview", "⊞", "Dashboard")]),
    (
        "CUSTOMERS",
        [
            ("customer_360", "👤", "Customer 360"),
            ("eda", "📊", "Data Analysis & EDA"),
        ],
    ),
    (
        "INTELLIGENCE",
        [
            ("churn_detector", "🛡️", "Churn Detector"),
            ("predictor", "⚡", "Live Predictor"),
            ("retention", "📋", "Retention Playbooks"),
        ],
    ),
    (
        "MONITORING & SQL",
        [
            ("monitoring", "📈", "Model Performance"),
            ("sql_studio", "🗄️", "SQL Studio"),
        ],
    ),
]


@st.cache_resource(show_spinner="Loading Sentinel Hybrid ML engine...")
def load_predictor() -> ChurnPredictor:
    return ChurnPredictor(MODEL_BUNDLE_PATH)


@st.cache_data(show_spinner=False)
def load_static_artifacts() -> tuple[pd.DataFrame, dict, dict, dict]:
    portfolio = pd.read_csv(SCORED_PORTFOLIO_PATH)
    metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
    global_imp = json.loads(GLOBAL_IMPORTANCE_PATH.read_text(encoding="utf-8"))
    quality = json.loads(DATA_QUALITY_PATH.read_text(encoding="utf-8"))
    return portfolio, metrics, global_imp, quality


def _render_sidebar(metrics: dict) -> str:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "churn_detector"

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-row">
                <svg width="30" height="30" viewBox="0 0 36 36" fill="none">
                    <defs>
                        <linearGradient id="riqGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
                            <stop offset="0%" stop-color="#2563EB"/>
                            <stop offset="100%" stop-color="#7C3AED"/>
                        </linearGradient>
                    </defs>
                    <path d="M18 3L31 18L18 33L5 18L18 3Z" fill="url(#riqGrad)"/>
                    <path d="M18 9L25 18L18 27L11 18L18 9Z" fill="#FFFFFF" fill-opacity="0.32"/>
                </svg>
                <div>
                    <div class="brand-name">RetainIQ</div>
                    <div class="brand-sub">Churn Intelligence Suite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active = st.session_state["active_page"]
        for group_label, items in NAV_GROUPS:
            st.markdown(f'<div class="nav-section-label">{group_label}</div>', unsafe_allow_html=True)
            for page_key, icon, label in items:
                btn_type = "primary" if active == page_key else "secondary"
                if st.button(f"{icon}  {label}", key=f"nav_{page_key}", type=btn_type, width="stretch"):
                    st.session_state["active_page"] = page_key
                    st.rerun()

        champ = metrics["models"][metrics["champion_name"]]["test_metrics"]
        drift_st = metrics["drift_summary_test"]["overall_status"]
        dot_color = "#10B981" if drift_st == "Healthy" else "#F59E0B"
        st.markdown(
            f"""
            <div class="sidebar-status">
                <div class="status-title">
                    <span style="width:8px;height:8px;border-radius:50%;background:{dot_color};display:inline-block;"></span>
                    Sentinel Engine Online
                </div>
                <div>Test ROC-AUC: <b>{champ['roc_auc']:.4f}</b></div>
                <div>Test PR-AUC: <b>{champ['pr_auc']:.4f}</b></div>
                <div>Drift Status: <b>{drift_st}</b></div>
                <div style="color:#94A3B8;margin-top:4px;font-size:0.68rem;">{metrics['model_version']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"]


def main() -> None:
    if not MODEL_BUNDLE_PATH.exists() or not DB_PATH.exists() or not SCORED_PORTFOLIO_PATH.exists():
        st.error(
            "Artifacts or SQLite database not found. Run `python -m src.train` from the project root first."
        )
        st.stop()

    predictor = load_predictor()
    portfolio_df, metrics, global_imp, quality_report = load_static_artifacts()
    page = _render_sidebar(metrics)

    st.markdown('<div class="main-area">', unsafe_allow_html=True)
    if page == "overview":
        render_overview(portfolio_df, metrics)
    elif page == "customer_360":
        render_customer_360(portfolio_df, predictor)
    elif page == "eda":
        render_eda(portfolio_df, quality_report)
    elif page == "churn_detector":
        render_churn_detector(portfolio_df, metrics, global_imp, predictor)
    elif page == "predictor":
        render_predictor_view(portfolio_df, predictor)
    elif page == "retention":
        render_retention_view(portfolio_df)
    elif page == "monitoring":
        render_monitoring_view(portfolio_df, metrics)
    elif page == "sql_studio":
        render_sql_studio()
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
