"""Interactive Live Predictor, What-If Simulator & Batch CSV Scoring view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    CONTRACT_TYPES,
    PAYMENT_METHODS,
    PLAN_TIERS,
    REGIONS,
    SEGMENTS,
    SERVICE_TYPES,
)
from src.database import log_predictions
from src.features import RAW_MODEL_FEATURES
from src.predictor import ChurnPredictor
from ui.charts import fig_driver_contributions, fig_gauge_probability
from ui.styles import format_currency, render_page_header


def render_predictor_view(portfolio_df: pd.DataFrame, predictor: ChurnPredictor) -> None:
    render_page_header(
        breadcrumb_parts=["Dashboard", "Intelligence", "Live Predictor"],
        title="Live Churn Predictor & What-If Simulator",
        subtitle="Score an individual account in real time, simulate retention interventions before spending budget, or batch-score uploaded CSV files",
        badge_text="Real-Time Inference",
        icon_svg="zap",
    )

    tab_single, tab_batch = st.tabs(["🎯 Single Customer & What-If", "📂 Batch CSV Scoring"])

    with tab_single:
        col_in, col_out = st.columns([1.15, 1.35], gap="medium")
        with col_in:
            with st.container(border=True):
                st.markdown('<div class="card-title">Customer Profile Inputs</div>', unsafe_allow_html=True)
                p1, p2 = st.columns(2)
                with p1:
                    company_name = st.text_input("Account Name", value="Meridian Telecom Pvt Ltd", key="lp_name")
                    segment = st.selectbox("Segment", SEGMENTS, index=0, key="lp_seg")
                    service_type = st.selectbox("Industry Vertical", SERVICE_TYPES, index=0, key="lp_svc")
                    plan_tier = st.selectbox("Plan Tier", PLAN_TIERS, index=2, key="lp_tier")
                    contract_type = st.selectbox("Contract Type", CONTRACT_TYPES, index=0, key="lp_contract")
                    payment_method = st.selectbox("Payment Method", PAYMENT_METHODS, index=3, key="lp_pay")
                    region = st.selectbox("Region", REGIONS, index=0, key="lp_reg")
                with p2:
                    tenure_months = st.slider("Tenure (months)", 0, 60, 7, key="lp_tenure")
                    monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=20000.0, value=3200.0, step=50.0, key="lp_mc")
                    health_score = st.slider("Health Score (0–100)", 5, 100, 44, key="lp_hs")
                    nps_score = st.slider("NPS Score (0–10)", 0, 10, 4, key="lp_nps")
                    seat_util = st.slider("Plan / Seat Utilization (%)", 5, 100, 38, key="lp_util")
                    usage_trend = st.slider("3M Usage Trend (%)", -70, 50, -24, key="lp_utrend")
                    login_days = st.slider("Days Since Last Login", 0, 90, 21, key="lp_login")

                with st.expander("Support, Billing & Add-on Signals", expanded=True):
                    s1, s2, s3 = st.columns(3)
                    with s1:
                        tickets = st.number_input("Support Tickets (90d)", 0, 16, 4, key="lp_tix")
                        res_hours = st.number_input("Avg Resolution (hrs)", 1.0, 120.0, 42.0, step=1.0, key="lp_res")
                    with s2:
                        pay_fails = st.number_input("Payment Failures (90d)", 0, 5, 1, key="lp_pf")
                        renewal_days = st.number_input("Days to Renewal", 1, 365, 22, key="lp_ren")
                    with s3:
                        bundles = st.number_input("Bundled Products", 1, 4, 1, key="lp_bun")
                        usage_idx = st.number_input("Monthly Usage Index", 5.0, 220.0, 74.0, step=5.0, key="lp_uidx")
                    a1, a2, a3, a4 = st.columns(4)
                    autopay = int(a1.checkbox("Auto-Pay ON", value=False, key="lp_ap"))
                    tech_sup = int(a2.checkbox("Tech Support", value=False, key="lp_ts"))
                    sec_pack = int(a3.checkbox("Security Add-on", value=False, key="lp_sec"))
                    price_inc = int(a4.checkbox("Price Hike (6m)", value=True, key="lp_pi"))

            customer = {
                "customer_id": "SIM-LIVE-001",
                "company_name": company_name,
                "segment": segment,
                "service_type": service_type,
                "plan_tier": plan_tier,
                "region": region,
                "contract_type": contract_type,
                "payment_method": payment_method,
                "autopay_enabled": autopay,
                "tenure_months": tenure_months,
                "monthly_charges": monthly_charges,
                "annual_revenue": monthly_charges * 12.0,
                "total_charges": monthly_charges * max(tenure_months, 1),
                "health_score": float(health_score),
                "nps_score": float(nps_score),
                "seat_utilization_pct": float(seat_util),
                "avg_monthly_usage_index": float(usage_idx),
                "usage_trend_3m_pct": float(usage_trend),
                "days_since_last_login": login_days,
                "support_tickets_90d": tickets,
                "avg_resolution_hours": float(res_hours),
                "payment_failures_90d": pay_fails,
                "days_to_renewal": renewal_days,
                "tech_support_addon": tech_sup,
                "security_backup_addon": sec_pack,
                "multi_product_count": bundles,
                "price_increase_last_6m": price_inc,
            }

        with col_out:
            exp = predictor.explain_single(customer, top_k=8)
            rec = exp["recommendation"]

            with st.container(border=True):
                g1, g2 = st.columns([1.2, 1.0], vertical_alignment="center")
                with g1:
                    st.plotly_chart(fig_gauge_probability(exp["churn_probability"]), width="stretch", key="lp_gauge")
                with g2:
                    badge_cls = f"badge-{exp['risk_tier'].lower()}"
                    st.markdown(
                        f"""
                        <div style="padding:6px 4px;">
                            <span class="badge {badge_cls}" style="font-size:0.82rem;padding:4px 12px;">{exp['risk_tier']} Risk Tier</span>
                            <div style="margin-top:12px;font-size:0.78rem;color:#64748B;">ANNUAL REVENUE AT RISK</div>
                            <div style="font-size:1.75rem;font-weight:800;color:#DC2626;">{format_currency(exp['annual_revenue_at_risk'], compact=False)}</div>
                            <div style="font-size:0.8rem;color:#475569;margin-top:6px;">
                                ARR: <b>{format_currency(exp['annual_revenue'], compact=False)}</b><br/>
                                Model Agreement Confidence: <b>{exp['confidence_pct']:.1f}%</b><br/>
                                XGB: <b>{exp['xgb_probability']*100:.1f}%</b> · LR: <b>{exp['lr_probability']*100:.1f}%</b> · RF: <b>{exp['rf_probability']*100:.1f}%</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                if st.button("💾 Log This Prediction to SQLite", key="lp_log_btn"):
                    log_df = pd.DataFrame(
                        [
                            {
                                "customer_id": None,
                                "churn_probability": exp["churn_probability"],
                                "risk_tier": exp["risk_tier"],
                                "annual_revenue_at_risk": exp["annual_revenue_at_risk"],
                                "top_driver": exp["top_driver"],
                                "recommended_action": rec["recommended_action"],
                            }
                        ]
                    )
                    log_predictions(log_df, model_version=predictor.model_version, source="live_simulator")
                    st.success("Prediction saved to SQLite `predictions_log` (source=`live_simulator`).")

            with st.container(border=True):
                st.markdown('<div class="card-title">Local Explanation (Top SHAP + LR Risk Drivers)</div>', unsafe_allow_html=True)
                st.plotly_chart(fig_driver_contributions(exp["top_drivers"], height=265), width="stretch", key="lp_drivers")

            with st.container(border=True):
                st.markdown('<div class="card-title">⚡ What-If Retention Intervention Simulator</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-subtitle">Toggle realistic actions to measure expected churn probability reduction before executing</div>', unsafe_allow_html=True)
                w1, w2 = st.columns(2)
                sim_annual = w1.checkbox("Migrate to Annual Contract", value=True, key="sim_ann")
                sim_autopay = w1.checkbox("Enable Auto-Pay (UPI/Card)", value=True, key="sim_ap")
                sim_support = w2.checkbox("Resolve Tickets + Tech Add-on", value=True, key="sim_sup")
                sim_discount = w2.slider("Loyalty Discount (%)", 0, 25, 10, key="sim_disc")

                sim_cust = dict(customer)
                if sim_annual:
                    sim_cust["contract_type"] = "One year"
                    sim_cust["days_to_renewal"] = 300
                if sim_autopay:
                    sim_cust["autopay_enabled"] = 1
                    sim_cust["payment_failures_90d"] = 0
                if sim_support:
                    sim_cust["support_tickets_90d"] = max(0, int(tickets) - 3)
                    sim_cust["avg_resolution_hours"] = min(float(res_hours), 16.0)
                    sim_cust["tech_support_addon"] = 1
                    sim_cust["health_score"] = min(100.0, float(health_score) + 18.0)
                    sim_cust["nps_score"] = min(10.0, float(nps_score) + 2.0)
                if sim_discount > 0:
                    sim_cust["monthly_charges"] = monthly_charges * (1.0 - sim_discount / 100.0)
                    sim_cust["annual_revenue"] = sim_cust["monthly_charges"] * 12.0
                    sim_cust["price_increase_last_6m"] = 0

                sim_exp = predictor.explain_single(sim_cust, top_k=5)
                delta_pp = (sim_exp["churn_probability"] - exp["churn_probability"]) * 100.0
                delta_arr = exp["annual_revenue_at_risk"] - sim_exp["annual_revenue_at_risk"]

                sm1, sm2, sm3 = st.columns(3)
                sm1.metric("Current Risk", f"{exp['churn_probability']*100:.1f}%")
                sm2.metric("Post-Action Risk", f"{sim_exp['churn_probability']*100:.1f}%", f"{delta_pp:+.1f} pp", delta_color="inverse")
                sm3.metric("ARR Exposure Reduced", format_currency(delta_arr))

            with st.container(border=True):
                st.markdown(f'<div class="card-title">Recommended Playbook: {rec["recommended_action"]}</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="card-subtitle">Channel: <b>{rec["channel"]}</b> · SLA: <b>{rec["urgency"]}</b> · '
                    f'Est. Cost: <b>{format_currency(rec["estimated_cost"], compact=False)}</b> · '
                    f'Expected Save: <b>{format_currency(rec["expected_arr_saved"], compact=False)}</b> · '
                    f'ROI: <b>{rec["expected_roi_pct"]:.0f}%</b></div>',
                    unsafe_allow_html=True,
                )
                for step in rec["action_steps"]:
                    st.markdown(f'<div class="playbook-step">{step}</div>', unsafe_allow_html=True)

    with tab_batch:
        with st.container(border=True):
            st.markdown('<div class="card-title">Upload Customer CSV for Batch Churn Scoring</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-subtitle">Download the sample CSV template, upload your own file, score all rows with Sentinel Engine, and export or log to SQLite.</div>',
                unsafe_allow_html=True,
            )
            template_cols = ["customer_id", "company_name"] + RAW_MODEL_FEATURES
            sample_csv = portfolio_df[[c for c in template_cols if c in portfolio_df.columns]].head(25)
            st.download_button(
                "↓ Download Sample Input CSV (25 rows)",
                data=sample_csv.to_csv(index=False).encode("utf-8"),
                file_name="retainiq_batch_template.csv",
                mime="text/csv",
            )
            uploaded = st.file_uploader("Upload CSV file", type=["csv"], key="batch_upload")
            if uploaded is not None:
                try:
                    up_df = pd.read_csv(uploaded)
                    scored = predictor.score_batch(up_df)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Rows Scored", f"{len(scored):,}")
                    c2.metric("High-Risk Accounts", f"{int((scored['risk_tier']=='High').sum()):,}")
                    c3.metric("Total ARR at Risk", format_currency(float(scored["annual_revenue_at_risk"].sum())))

                    show_cols = [
                        c for c in ["customer_id", "company_name", "segment", "churn_probability", "risk_tier", "annual_revenue_at_risk", "top_driver", "recommended_action"]
                        if c in scored.columns
                    ]
                    st.dataframe(scored[show_cols].sort_values("churn_probability", ascending=False), hide_index=True, width="stretch")

                    b1, b2 = st.columns([1.2, 1.2])
                    b1.download_button(
                        "↓ Download Scored Predictions CSV",
                        data=scored.to_csv(index=False).encode("utf-8"),
                        file_name="retainiq_scored_batch.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                    if b2.button("💾 Log Batch Predictions to SQLite", type="primary", width="stretch", key="batch_log_sql"):
                        n = log_predictions(scored, model_version=predictor.model_version, source="csv_batch_upload")
                        st.success(f"Logged {n} scored rows into SQLite `predictions_log`.")
                except Exception as exc:
                    st.error(f"Could not score uploaded CSV: {exc}")
