"""Executive Dashboard Overview view."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS
from ui.charts import _base_layout
from ui.styles import format_currency, render_kpi_card, render_page_header


def render_overview(portfolio_df: pd.DataFrame, metrics: dict) -> None:
    render_page_header(
        breadcrumb_parts=["Dashboard", "Executive Overview"],
        title="Executive Churn Overview",
        subtitle="Portfolio-wide revenue health across Telecom Mobile, Broadband Fiber, OTT Streaming, Digital Banking, and Cloud Subscriptions",
        badge_text=f"Model {metrics['model_version']}",
        icon_svg="grid",
    )

    total_arr = float(portfolio_df["annual_revenue"].sum())
    arr_at_risk = float(portfolio_df["annual_revenue_at_risk"].sum())
    churned_arr = float(portfolio_df.loc[portfolio_df["churned"] == 1, "annual_revenue"].sum())
    n_high = int((portfolio_df["risk_tier"] == "High").sum())
    potential_saved = arr_at_risk * 0.35
    champ_m = metrics["models"][metrics["champion_name"]]["test_metrics"]

    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        render_kpi_card("Total Monitored ARR", format_currency(total_arr), f"{len(portfolio_df):,} active accounts", "💼")
    with k2:
        render_kpi_card("Realized Churn ARR", format_currency(churned_arr), f"{portfolio_df['churned'].mean()*100:.1f}% historical churn rate", "📉")
    with k3:
        render_kpi_card("Forecast ARR at Risk", format_currency(arr_at_risk), f"{n_high:,} high-risk accounts flagged", "⚠️")
    with k4:
        render_kpi_card("Recoverable ARR (35%)", format_currency(potential_saved), "Estimated save w/ targeted playbooks", "💰")
    with k5:
        render_kpi_card("Champion ROC-AUC", f"{champ_m['roc_auc']:.3f}", f"PR-AUC: {champ_m['pr_auc']:.3f} · F1: {champ_m['f1']:.3f}", "🎯")

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="small")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="card-title">Churn Rate & ARR Exposure by Industry Vertical</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Benchmark across Airtel/Jio telecom, Netflix OTT, Banking & SaaS verticals</div>', unsafe_allow_html=True)
            v_df = (
                portfolio_df.groupby("service_type")
                .agg(
                    accounts=("customer_id", "count"),
                    churn_rate=("churned", lambda s: s.mean() * 100.0),
                    pred_prob=("churn_probability", lambda s: s.mean() * 100.0),
                    arr_risk=("annual_revenue_at_risk", "sum"),
                )
                .reset_index()
                .sort_values("churn_rate", ascending=True)
            )
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    y=v_df["service_type"],
                    x=v_df["churn_rate"],
                    orientation="h",
                    name="Actual Churn %",
                    marker=dict(color=COLORS["danger"]),
                    text=[f"{x:.1f}%" for x in v_df["churn_rate"]],
                    textposition="outside",
                )
            )
            fig.add_trace(
                go.Bar(
                    y=v_df["service_type"],
                    x=v_df["pred_prob"],
                    orientation="h",
                    name="Avg Predicted %",
                    marker=dict(color=COLORS["primary"], opacity=0.85),
                )
            )
            layout = _base_layout(height=300, margin=dict(l=130, r=36, t=12, b=42))
            layout.update(
                barmode="group",
                xaxis=dict(ticksuffix="%", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, v_df["churn_rate"].max() * 1.35]),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            )
            fig.update_layout(**layout)
            st.plotly_chart(fig, width="stretch", key="ov_vertical")

    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-title">Churn Risk Heatmap: Segment × Contract Type</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Average predicted churn probability (%) exposing retention hotspots</div>', unsafe_allow_html=True)
            piv = portfolio_df.pivot_table(
                index="segment",
                columns="contract_type",
                values="churn_probability",
                aggfunc="mean",
            ) * 100.0
            seg_order = ["Enterprise", "Mid-Market", "SMB"]
            con_order = ["Month-to-month", "One year", "Two year"]
            piv = piv.reindex(index=seg_order, columns=con_order)

            fig_hm = go.Figure(
                go.Heatmap(
                    z=piv.values,
                    x=list(piv.columns),
                    y=list(piv.index),
                    colorscale=[[0, "#ECFDF5"], [0.45, "#FEF3C7"], [1, "#EF4444"]],
                    text=[[f"{v:.1f}%" for v in row] for row in piv.values],
                    texttemplate="%{text}",
                    textfont=dict(size=14, color=COLORS["text"]),
                    showscale=False,
                    hovertemplate="<b>%{y} · %{x}</b><br>Avg Churn Prob: %{z:.1f}%<extra></extra>",
                )
            )
            layout_hm = _base_layout(height=300, margin=dict(l=90, r=20, t=12, b=36))
            fig_hm.update_layout(**layout_hm)
            st.plotly_chart(fig_hm, width="stretch", key="ov_heatmap")

    # Industry Application Cards
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="card-title">Real-World Industry Applications</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-subtitle">How RetainIQ adapts across Telecom, Streaming, Banking, and SaaS subscription leaders</div>', unsafe_allow_html=True)
        i1, i2, i3, i4 = st.columns(4, gap="small")
        cards = [
            ("📶 Telecom (Airtel / Jio)", "Predict postpaid & broadband churn from data drops, SIM inactivity, outage tickets, and ARPU shifts; trigger yearly bundle offers."),
            ("🎬 Streaming (Netflix / OTT)", "Detect silent churn from login gaps, declining watch hours, and failed card retries; nudge personalized content & ad-tier saves."),
            ("🏦 Banking & FinTech", "Identify card & salary-account attrition via txn velocity drops, service disputes, and fee sensitivity; deploy RM retention calls."),
            ("☁️ B2B SaaS / Cloud", "Monitor health scores, seat utilization, NPS, and renewal timing; auto-route high-ARR accounts into Executive QBR rescue queues."),
        ]
        for col, (title, desc) in zip((i1, i2, i3, i4), cards):
            with col:
                st.markdown(
                    f"""
                    <div class="playbook-card">
                        <div class="playbook-title">{title}</div>
                        <div style="font-size:0.8rem;color:#475569;line-height:1.45;">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
