"""Hero Churn Detector view — mirrors the light-mode Lucidly Churn Detector layout."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PLAN_TIERS, SEGMENTS, SERVICE_TYPES
from src.database import create_retention_campaign, log_predictions
from src.predictor import ChurnPredictor
from src.recommendations import PLAYBOOKS
from ui.charts import (
    fig_arr_at_risk_by_segment,
    fig_churn_probability_trend,
    fig_global_importance,
    fig_risk_distribution,
)
from ui.styles import format_currency, render_kpi_card, render_page_header


def render_churn_detector(
    portfolio_df: pd.DataFrame,
    metrics: dict,
    global_imp: dict,
    predictor: ChurnPredictor,
) -> None:
    # Header Row with purple "Explain Drivers" button on top right
    h_col, btn_col = st.columns([5.2, 1.15], vertical_alignment="center")
    with h_col:
        render_page_header(
            breadcrumb_parts=["Dashboard", "Intelligence", "Churn Detector"],
            title="Churn Detector",
            subtitle="Hybrid XGBoost + logistic regression model predicting churn probability with confidence scores and top risk drivers",
            badge_text="Sentinel Engine",
            icon_svg="shield",
        )
    with btn_col:
        st.markdown('<div class="purple-btn">', unsafe_allow_html=True)
        if st.button("✨ Explain Drivers", key="cd_explain_btn", width="stretch"):
            st.session_state["show_cd_drivers"] = not st.session_state.get("show_cd_drivers", False)
        st.markdown("</div>", unsafe_allow_html=True)

    # Filter & Action Toolbar (matches screenshot row!)
    with st.container(border=True):
        t1, t2, t3, t4, t5, t6, t7 = st.columns([2.2, 1.15, 1.15, 1.1, 0.85, 0.95, 1.25], vertical_alignment="bottom")
        with t1:
            search_q = st.text_input(
                "Search",
                placeholder="🔍 Search accounts at risk...",
                label_visibility="collapsed",
                key="cd_search",
            )
        with t2:
            seg_sel = st.selectbox("Segment", ["All Segments"] + SEGMENTS, label_visibility="collapsed", key="cd_seg")
        with t3:
            tier_sel = st.selectbox("Tier", ["All Tiers"] + PLAN_TIERS, label_visibility="collapsed", key="cd_tier")
        with t4:
            risk_sel = st.selectbox(
                "Risk", ["All Risk Levels", "High", "Medium", "Low"], label_visibility="collapsed", key="cd_risk"
            )
        with t5:
            csv_placeholder = st.empty()
        with t6:
            log_clicked = st.button("↗ To SQL", key="cd_log_sql", width="stretch")
        with t7:
            camp_clicked = st.button("+ Create Campaign", type="primary", key="cd_campaign_btn", width="stretch")

    # Optional secondary industry filter strip (compact)
    svc_col, thr_col = st.columns([2.0, 3.0], vertical_alignment="center")
    with svc_col:
        svc_sel = st.multiselect(
            "Industry / Service Verticals",
            SERVICE_TYPES,
            default=[],
            placeholder="All verticals (Telecom, Broadband, OTT, Banking, Cloud)",
            label_visibility="collapsed",
            key="cd_services",
        )
    with thr_col:
        high_thr = st.slider(
            "High-Risk Probability Threshold",
            min_value=0.35,
            max_value=0.80,
            value=0.60,
            step=0.05,
            format="%.2f",
            label_visibility="visible",
            key="cd_high_thr",
            help="Re-tiers monitored accounts dynamically without retraining.",
        )

    # Apply dynamic risk tier & filters
    df = portfolio_df.copy()
    med_thr = min(0.30, high_thr - 0.15)
    df["risk_tier"] = df["churn_probability"].apply(
        lambda p: "High" if p >= high_thr else ("Medium" if p >= med_thr else "Low")
    )

    if search_q.strip():
        q = search_q.strip().lower()
        df = df[
            df["company_name"].str.lower().str.contains(q, na=False)
            | df["customer_id"].str.lower().str.contains(q, na=False)
            | df["top_driver"].str.lower().str.contains(q, na=False)
        ]
    if seg_sel != "All Segments":
        df = df[df["segment"] == seg_sel]
    if tier_sel != "All Tiers":
        df = df[df["plan_tier"] == tier_sel]
    if risk_sel != "All Risk Levels":
        df = df[df["risk_tier"] == risk_sel]
    if svc_sel:
        df = df[df["service_type"].isin(svc_sel)]

    # Wire Export CSV button inside toolbar
    export_cols = [
        "customer_id", "company_name", "segment", "service_type", "plan_tier",
        "contract_type", "monthly_charges", "annual_revenue", "churn_probability",
        "risk_tier", "annual_revenue_at_risk", "health_score", "nps_score",
        "top_driver", "recommended_action", "sla_urgency",
    ]
    csv_placeholder.download_button(
        "↓ Export",
        data=df[[c for c in export_cols if c in df.columns]].to_csv(index=False).encode("utf-8"),
        file_name="retainiq_churn_risk_accounts.csv",
        mime="text/csv",
        width="stretch",
        key="cd_export_csv",
    )

    # Handle SQL Log button
    if log_clicked:
        top_slice = df.sort_values("annual_revenue_at_risk", ascending=False).head(50)
        if top_slice.empty:
            st.warning("No matching accounts to log.")
        else:
            n_logged = log_predictions(top_slice, model_version=predictor.model_version, source="dashboard_snapshot")
            st.success(f"Logged top {n_logged} filtered priority accounts to SQLite `predictions_log`.")

    # Toggle Campaign Creator drawer
    if camp_clicked:
        st.session_state["show_cd_campaign"] = not st.session_state.get("show_cd_campaign", False)

    # Sentinel AI Insight Callout Banner (mirrors screenshot red-tinted alert box!)
    drivers_txt = ", ".join(
        f"{d['label'].lower()} ({d['weight']:+.2f})" for d in global_imp.get("callout_drivers", [])[:4]
    )
    w_xgb = predictor.w_xgb
    st.markdown(
        f"""
        <div class="sentinel-banner">
            <span style="font-size:1rem;line-height:1.25;">⚠️</span>
            <div>
                <strong>Sentinel AI:</strong> Hybrid model combining <b>XGBoost ({w_xgb:.0%}) + Logistic Regression ({1-w_xgb:.0%})</b>
                analyzing health score, usage trends, NPS, seat utilization, payment failures, and renewal timing.
                Top learned risk drivers (standardized log-odds): <b>{drivers_txt}</b>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Optional Explain Drivers panel (toggled by purple button)
    if st.session_state.get("show_cd_drivers", False):
        with st.container(border=True):
            c_left, c_right = st.columns([1.6, 1.0])
            with c_left:
                st.markdown('<div class="card-title">Global Feature Importance (SHAP + Linear Blend)</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-subtitle">Red = pushes churn probability up · Blue = protective retention factor</div>', unsafe_allow_html=True)
                imp_df = pd.DataFrame(global_imp["features"])
                st.plotly_chart(fig_global_importance(imp_df, top_n=10), width="stretch", key="cd_global_imp")
            with c_right:
                st.markdown('<div class="card-title">Top Risk Drivers Table</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-subtitle">Combined XGBoost TreeSHAP & LR weights</div>', unsafe_allow_html=True)
                show_imp = imp_df[["label", "hybrid_importance_pct", "lr_coef_signed", "direction"]].head(10).copy()
                show_imp.columns = ["Driver", "Share %", "LR Coef", "Effect"]
                st.dataframe(show_imp, hide_index=True, width="stretch", height=300)

    # Optional Create Retention Campaign drawer (persists to SQLite!)
    if st.session_state.get("show_cd_campaign", False):
        with st.container(border=True):
            st.markdown('<div class="card-title">Launch Retention Campaign (Saved to SQLite)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Targets the highest-ARR accounts currently matching your filters above.</div>', unsafe_allow_html=True)
            f1, f2, f3, f4 = st.columns([1.8, 1.6, 0.9, 1.0])
            with f1:
                camp_name = st.text_input("Campaign Name", value=f"{seg_sel} {risk_sel} Retention Wave", key="cd_cname")
            with f2:
                pb_keys = list(PLAYBOOKS.keys())
                pb_sel = st.selectbox(
                    "Retention Playbook",
                    pb_keys,
                    format_func=lambda k: PLAYBOOKS[k].title,
                    key="cd_pb",
                )
            with f3:
                top_n_camp = st.number_input("Max Accounts", min_value=5, max_value=250, value=25, step=5, key="cd_cn")
            with f4:
                st.write("")
                st.write("")
                launch = st.button("Launch & Save", type="primary", width="stretch", key="cd_claunch")
            if launch:
                targets = df.sort_values("annual_revenue_at_risk", ascending=False).head(int(top_n_camp))
                if targets.empty:
                    st.error("No accounts match current filters.")
                else:
                    pb = PLAYBOOKS[pb_sel]
                    est_cost = float(len(targets) * max(60.0, targets["annual_revenue"].mean() * 0.10))
                    est_saved = float(targets["annual_revenue_at_risk"].sum() * (pb.expected_lift_pct / 100.0))
                    cid = create_retention_campaign(
                        campaign_name=camp_name.strip() or "Retention Campaign",
                        segment_filter=seg_sel,
                        risk_tier=risk_sel,
                        playbook_title=pb.title,
                        channel=pb.channel,
                        members_df=targets,
                        estimated_cost=est_cost,
                        expected_arr_saved=est_saved,
                        status="Active",
                    )
                    st.session_state["show_cd_campaign"] = False
                    st.success(
                        f"Campaign #{cid} **{camp_name}** created with {len(targets)} accounts "
                        f"(Expected ARR saved: {format_currency(est_saved)}). View it in Retention Playbooks!"
                    )

    if df.empty:
        st.warning("No accounts match the active filter criteria. Clear search or relax filters.")
        return

    # Compute KPI metrics on filtered slice
    n_accounts = len(df)
    high_count = int((df["risk_tier"] == "High").sum())
    pct_at_risk = (high_count / n_accounts * 100.0) if n_accounts else 0.0
    arr_at_risk = float(df["annual_revenue_at_risk"].sum())
    pred_churn_rate = float(df["churn_probability"].mean() * 100.0)
    retention_prob = 100.0 - pred_churn_rate

    # MoM delta from monthly trend
    monthly_df = pd.DataFrame(metrics["monthly_monitoring"])
    if len(monthly_df) >= 2:
        mom_delta = float(monthly_df["actual_churn_rate_pct"].iloc[-1] - monthly_df["actual_churn_rate_pct"].iloc[-2])
    else:
        mom_delta = 0.0
    delta_cls = "kpi-delta-good" if mom_delta <= 0 else "kpi-delta-bad"
    delta_arrow = "↓" if mom_delta <= 0 else "↑"
    test_auc = metrics["models"][metrics["champion_name"]]["test_metrics"]["roc_auc"]

    # 5 KPI Cards Row (exact structure of screenshot!)
    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        render_kpi_card(
            "Accounts Monitored",
            f"{n_accounts:,}",
            "Filtered customer base",
            icon_char="👥",
        )
    with k2:
        render_kpi_card(
            "% High Risk",
            f"{pct_at_risk:.1f}%",
            f'<span class="{delta_cls}">{delta_arrow} {abs(mom_delta):.1f} pp MoM</span> · {high_count:,} accts',
            icon_char="⚠️",
        )
    with k3:
        render_kpi_card(
            "ARR at Risk",
            format_currency(arr_at_risk),
            "Expected annual revenue exposure",
            icon_char="$",
        )
    with k4:
        render_kpi_card(
            "Predicted Churn Rate",
            f"{pred_churn_rate:.1f}%",
            f"Held-out Test AUC: {test_auc:.3f}",
            icon_char="📉",
        )
    with k5:
        render_kpi_card(
            "Retention Probability",
            f"{retention_prob:.1f}%",
            "Ensemble average confidence",
            icon_char="🛡️",
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # 3 Charts Row (mirrors screenshot exactly: Pie | Coral Bar | Trend Line!)
    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="card-title">Risk Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">High / Medium / Low risk account counts</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_risk_distribution(df), width="stretch", key="cd_pie")
    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-title">ARR at Risk by Segment</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Probability-weighted annual revenue exposure</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_arr_at_risk_by_segment(df), width="stretch", key="cd_bar")
    with c3:
        with st.container(border=True):
            st.markdown('<div class="card-title">Churn Probability Trend</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Actual vs predicted rate + 3M forecast</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_churn_probability_trend(monthly_df), width="stretch", key="cd_trend")

    # Priority High-Risk Accounts Action Queue below the fold
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        q_head_l, q_head_r = st.columns([3.5, 1.5], vertical_alignment="center")
        with q_head_l:
            st.markdown('<div class="card-title">High-Risk Priority Accounts Queue</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-subtitle">Ranked by Priority Score (Churn Probability × ARR) so CSMs rescue highest revenue exposure first</div>',
                unsafe_allow_html=True,
            )
        with q_head_r:
            sort_opt = st.selectbox(
                "Sort by",
                ["ARR at Risk (High → Low)", "Churn Prob (High → Low)", "Health Score (Low → High)"],
                label_visibility="collapsed",
                key="cd_sort",
            )

        sort_map = {
            "ARR at Risk (High → Low)": ("annual_revenue_at_risk", False),
            "Churn Prob (High → Low)": ("churn_probability", False),
            "Health Score (Low → High)": ("health_score", True),
        }
        scol, sasc = sort_map[sort_opt]
        top_tbl = df.sort_values(scol, ascending=sasc).head(50).copy()
        top_tbl["churn_pct"] = (top_tbl["churn_probability"] * 100.0).round(1)

        display_cols = [
            "customer_id", "company_name", "segment", "service_type",
            "contract_type", "churn_pct", "risk_tier", "annual_revenue_at_risk",
            "health_score", "top_driver", "recommended_action", "sla_urgency",
        ]
        st.dataframe(
            top_tbl[display_cols],
            width="stretch",
            hide_index=True,
            height=380,
            column_config={
                "customer_id": st.column_config.TextColumn("ID", width="small"),
                "company_name": st.column_config.TextColumn("Account", width="medium"),
                "segment": st.column_config.TextColumn("Segment", width="small"),
                "service_type": st.column_config.TextColumn("Vertical", width="small"),
                "contract_type": st.column_config.TextColumn("Contract", width="small"),
                "churn_pct": st.column_config.ProgressColumn(
                    "Churn Prob %", format="%.1f%%", min_value=0, max_value=100, width="small"
                ),
                "risk_tier": st.column_config.TextColumn("Risk", width="small"),
                "annual_revenue_at_risk": st.column_config.NumberColumn("ARR at Risk", format="$%,.0f", width="small"),
                "health_score": st.column_config.NumberColumn("Health", format="%.0f", width="small"),
                "top_driver": st.column_config.TextColumn("Top Driver", width="medium"),
                "recommended_action": st.column_config.TextColumn("Recommended Playbook", width="large"),
                "sla_urgency": st.column_config.TextColumn("SLA", width="small"),
            },
        )
