"""Customer 360 directory & individual account deep-dive with SQL trajectory & SHAP."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS, SEGMENTS, SERVICE_TYPES
from src.database import run_readonly_query
from src.predictor import ChurnPredictor
from ui.charts import _base_layout, fig_driver_contributions, fig_gauge_probability
from ui.styles import format_currency, render_page_header


def render_customer_360(portfolio_df: pd.DataFrame, predictor: ChurnPredictor) -> None:
    render_page_header(
        breadcrumb_parts=["Dashboard", "Customers", "Customer 360"],
        title="Customer 360 Profile",
        subtitle="Inspect individual customer telemetry, 3-month SQL billing & usage trends, support tickets, local SHAP explanations, and personalized retention drafts",
        badge_text="Live SQL + SHAP",
        icon_svg="users",
    )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.8, 1.1, 1.2, 1.1])
        with f1:
            q = st.text_input("Search Account / ID", placeholder="e.g. CUST-10012 or Meridian", key="c360_q")
        with f2:
            seg = st.selectbox("Segment", ["All"] + SEGMENTS, key="c360_seg")
        with f3:
            svc = st.selectbox("Vertical", ["All"] + SERVICE_TYPES, key="c360_svc")
        with f4:
            risk = st.selectbox("Risk Tier", ["All", "High", "Medium", "Low"], key="c360_risk")

    filtered = portfolio_df.copy()
    if q.strip():
        ql = q.strip().lower()
        filtered = filtered[
            filtered["customer_id"].str.lower().str.contains(ql, na=False)
            | filtered["company_name"].str.lower().str.contains(ql, na=False)
        ]
    if seg != "All":
        filtered = filtered[filtered["segment"] == seg]
    if svc != "All":
        filtered = filtered[filtered["service_type"] == svc]
    if risk != "All":
        filtered = filtered[filtered["risk_tier"] == risk]

    if filtered.empty:
        st.warning("No customers match your filters.")
        return

    filtered = filtered.sort_values("annual_revenue_at_risk", ascending=False)
    options = filtered["customer_id"].head(200).tolist()
    labels_map = {
        r["customer_id"]: f"{r['customer_id']} — {r['company_name']} ({r['risk_tier']} · {r['churn_probability']*100:.0f}% · {format_currency(r['annual_revenue_at_risk'])} risk)"
        for r in filtered.head(200).to_dict(orient="records")
    }
    selected_id = st.selectbox(
        "Select Customer Account (top 200 by ARR at risk)",
        options,
        format_func=lambda cid: labels_map[cid],
        key="c360_selected",
    )

    row = filtered[filtered["customer_id"] == selected_id].iloc[0].to_dict()
    explanation = predictor.explain_single(row, top_k=8)
    rec = explanation["recommendation"]
    badge_cls = f"badge-{explanation['risk_tier'].lower()}"

    # Account Summary Header Card
    st.markdown(
        f"""
        <div class="section-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <div style="font-size:1.25rem;font-weight:700;color:#0F172A;">{row['company_name']}
                    <span class="badge {badge_cls}" style="margin-left:8px;">{explanation['risk_tier']} Risk</span>
                    <span class="badge badge-info" style="margin-left:4px;">{row['segment']}</span>
                    <span class="badge badge-purple" style="margin-left:4px;">{row['service_type']}</span>
                </div>
                <div style="font-size:0.82rem;color:#64748B;margin-top:4px;">
                    ID: <b>{row['customer_id']}</b> · Plan: <b>{row['plan_tier']}</b> · Contract: <b>{row['contract_type']}</b> ·
                    Tenure: <b>{int(row['tenure_months'])} mo</b> · ARR: <b>{format_currency(row['annual_revenue'], compact=False)}</b> ·
                    Health: <b>{row['health_score']:.0f}/100</b> · Confidence: <b>{explanation['confidence_pct']:.1f}%</b>
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.74rem;color:#64748B;font-weight:600;">ARR AT RISK</div>
                <div style="font-size:1.5rem;font-weight:800;color:#DC2626;">{format_currency(explanation['annual_revenue_at_risk'], compact=False)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_g, col_d = st.columns([1.0, 1.65], gap="small")
    with col_g:
        with st.container(border=True):
            st.plotly_chart(fig_gauge_probability(explanation["churn_probability"]), width="stretch", key="c360_gauge")
            m1, m2, m3 = st.columns(3)
            m1.metric("XGBoost", f"{explanation['xgb_probability']*100:.1f}%")
            m2.metric("LogReg", f"{explanation['lr_probability']*100:.1f}%")
            m3.metric("RandomForest", f"{explanation['rf_probability']*100:.1f}%")
    with col_d:
        with st.container(border=True):
            st.markdown('<div class="card-title">Why This Account Is Flagged (Local SHAP + Linear Drivers)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Blended contribution of XGBoost TreeSHAP and Logistic Regression log-odds</div>', unsafe_allow_html=True)
            st.plotly_chart(
                fig_driver_contributions(explanation["top_drivers"], height=295),
                width="stretch",
                key="c360_drivers",
            )

    # SQL Billing Trajectory & Support Tickets Row
    billing_hist = run_readonly_query(
        """
        SELECT billing_month, monthly_bill, usage_index, health_score, active_days, payment_status
        FROM monthly_billing_history
        WHERE customer_id = ?
        ORDER BY billing_month;
        """,
        params=(selected_id,),
    )
    tickets_df = run_readonly_query(
        """
        SELECT ticket_id, created_month, category, severity, resolution_hours, csat_score
        FROM support_tickets
        WHERE customer_id = ?
        ORDER BY created_month DESC;
        """,
        params=(selected_id,),
    )

    b_col, t_col = st.columns([1.25, 1.0], gap="small")
    with b_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">3-Month Usage & Health Trajectory (SQLite)</div>', unsafe_allow_html=True)
            if billing_hist.empty:
                st.info("No historical billing snapshots found.")
            else:
                fig_tr = go.Figure()
                fig_tr.add_trace(
                    go.Scatter(
                        x=billing_hist["billing_month"],
                        y=billing_hist["health_score"],
                        name="Health Score",
                        mode="lines+markers",
                        line=dict(color=COLORS["primary"], width=2.5),
                    )
                )
                fig_tr.add_trace(
                    go.Scatter(
                        x=billing_hist["billing_month"],
                        y=billing_hist["usage_index"],
                        name="Usage Index",
                        mode="lines+markers",
                        line=dict(color=COLORS["accent"], width=2.3, dash="dash"),
                    )
                )
                layout_tr = _base_layout(height=230, margin=dict(l=38, r=16, t=12, b=36))
                layout_tr.update(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5))
                fig_tr.update_layout(**layout_tr)
                st.plotly_chart(fig_tr, width="stretch", key="c360_hist")
                st.dataframe(billing_hist, hide_index=True, width="stretch", height=130)

    with t_col:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">Recent Support Tickets ({len(tickets_df)})</div>', unsafe_allow_html=True)
            if tickets_df.empty:
                st.success("Zero support tickets logged in the last 90 days.")
            else:
                st.dataframe(tickets_df, hide_index=True, width="stretch", height=230)

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="info-banner" style="margin-bottom:0;">
                    <b>Recommended Action:</b> {rec['recommended_action']} ({rec['channel']} · SLA {rec['urgency']})<br/>
                    <span style="font-size:0.78rem;">Est. Cost: <b>{format_currency(rec['estimated_cost'], compact=False)}</b> ·
                    Expected Save: <b>{format_currency(rec['expected_arr_saved'], compact=False)}</b> ·
                    ROI: <b>{rec['expected_roi_pct']:.0f}%</b></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("✉️ View Personalized Customer Outreach Draft"):
        st.text_area("Outreach Template", value=rec["draft_message"], height=165, key="c360_draft")
