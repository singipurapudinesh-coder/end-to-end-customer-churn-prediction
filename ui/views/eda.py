"""Customer Data Analysis, EDA & Raw Data Quality Audit view."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS
from ui.charts import _base_layout
from ui.styles import render_page_header


def render_eda(portfolio_df: pd.DataFrame, quality_report: dict) -> None:
    render_page_header(
        breadcrumb_parts=["Dashboard", "Customers", "Data Analysis & EDA"],
        title="Customer Data Analysis & EDA",
        subtitle="Exploratory distributions, churn drivers by contract & payment method, correlation matrix, and automated raw data quality audit",
        badge_text=f"{len(portfolio_df):,} Clean Rows",
        icon_svg="activity",
    )

    t_eda, t_corr, t_dq = st.tabs(["📊 Behavioral Distributions", "🔗 Correlations & Cohorts", "🧹 Data Quality & Missingness"])

    with t_eda:
        c1, c2 = st.columns(2, gap="small")
        with c1:
            with st.container(border=True):
                st.markdown('<div class="card-title">Churn Rate by Contract & Auto-Pay</div>', unsafe_allow_html=True)
                grp = (
                    portfolio_df.groupby(["contract_type", "autopay_enabled"])["churned"]
                    .mean()
                    .mul(100)
                    .reset_index()
                )
                grp["Auto-Pay"] = grp["autopay_enabled"].map({1: "Auto-Pay ON", 0: "Manual Payment"})
                fig = go.Figure()
                for label, color in (("Manual Payment", COLORS["danger"]), ("Auto-Pay ON", COLORS["primary"])):
                    sub = grp[grp["Auto-Pay"] == label]
                    fig.add_trace(
                        go.Bar(
                            x=sub["contract_type"],
                            y=sub["churned"],
                            name=label,
                            marker_color=color,
                            text=[f"{v:.1f}%" for v in sub["churned"]],
                            textposition="outside",
                        )
                    )
                layout = _base_layout(height=300, margin=dict(l=42, r=16, t=18, b=42))
                layout.update(
                    barmode="group",
                    yaxis=dict(ticksuffix="%", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, grp["churned"].max() * 1.3]),
                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                )
                fig.update_layout(**layout)
                st.plotly_chart(fig, width="stretch", key="eda_contract")

        with c2:
            with st.container(border=True):
                st.markdown('<div class="card-title">Health Score Distribution: Churned vs Retained</div>', unsafe_allow_html=True)
                fig_h = go.Figure()
                for val, name, col in ((0, "Retained", COLORS["success"]), (1, "Churned", COLORS["danger"])):
                    fig_h.add_trace(
                        go.Histogram(
                            x=portfolio_df.loc[portfolio_df["churned"] == val, "health_score"],
                            name=name,
                            opacity=0.65,
                            marker_color=col,
                            nbinsx=28,
                            histnorm="probability density",
                        )
                    )
                layout_h = _base_layout(height=300, margin=dict(l=44, r=16, t=18, b=42))
                layout_h.update(
                    barmode="overlay",
                    xaxis=dict(title="Health Score (0–100)"),
                    yaxis=dict(title="Density", showgrid=True, gridcolor="#E2E8F0", griddash="dot"),
                    legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
                )
                fig_h.update_layout(**layout_h)
                st.plotly_chart(fig_h, width="stretch", key="eda_health")

        c3, c4 = st.columns(2, gap="small")
        with c3:
            with st.container(border=True):
                st.markdown('<div class="card-title">Churn Rate by Tenure Band</div>', unsafe_allow_html=True)
                tmp = portfolio_df.copy()
                tmp["tenure_band"] = pd.cut(
                    tmp["tenure_months"],
                    bins=[-1, 3, 6, 12, 24, 36, 120],
                    labels=["0–3m", "4–6m", "7–12m", "13–24m", "25–36m", "37m+"],
                ).astype(str)
                band_order = ["0–3m", "4–6m", "7–12m", "13–24m", "25–36m", "37m+"]
                tg = tmp.groupby("tenure_band")["churned"].mean().mul(100).reindex(band_order)
                fig_t = go.Figure(
                    go.Bar(
                        x=band_order,
                        y=tg.values,
                        marker_color=COLORS["warning"],
                        text=[f"{v:.1f}%" for v in tg.values],
                        textposition="outside",
                    )
                )
                layout_t = _base_layout(height=280, margin=dict(l=42, r=16, t=18, b=36))
                layout_t.update(yaxis=dict(ticksuffix="%", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, tg.max() * 1.3]))
                fig_t.update_layout(**layout_t)
                st.plotly_chart(fig_t, width="stretch", key="eda_tenure")

        with c4:
            with st.container(border=True):
                st.markdown('<div class="card-title">Support Tickets (90d) vs Churn Rate</div>', unsafe_allow_html=True)
                tk = portfolio_df.copy()
                tk["ticket_bucket"] = tk["support_tickets_90d"].clip(upper=6).astype(int).astype(str)
                tk.loc[tk["support_tickets_90d"] >= 6, "ticket_bucket"] = "6+"
                t_ord = ["0", "1", "2", "3", "4", "5", "6+"]
                tkg = tk.groupby("ticket_bucket")["churned"].mean().mul(100).reindex(t_ord)
                fig_tk = go.Figure(
                    go.Scatter(
                        x=t_ord,
                        y=tkg.values,
                        mode="lines+markers+text",
                        text=[f"{v:.0f}%" for v in tkg.values],
                        textposition="top center",
                        line=dict(color=COLORS["danger"], width=2.8),
                        marker=dict(size=8, color=COLORS["danger"]),
                    )
                )
                layout_tk = _base_layout(height=280, margin=dict(l=42, r=16, t=22, b=36))
                layout_tk.update(
                    xaxis=dict(title="Support Tickets Logged (Last 90 Days)"),
                    yaxis=dict(ticksuffix="%", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, min(100, tkg.max() * 1.32)]),
                )
                fig_tk.update_layout(**layout_tk)
                st.plotly_chart(fig_tk, width="stretch", key="eda_tickets")

    with t_corr:
        with st.container(border=True):
            st.markdown('<div class="card-title">Feature Correlation Matrix (Numeric Telemetry & Churn)</div>', unsafe_allow_html=True)
            corr_cols = [
                "churned", "health_score", "nps_score", "tenure_months",
                "monthly_charges", "seat_utilization_pct", "usage_trend_3m_pct",
                "days_since_last_login", "support_tickets_90d", "avg_resolution_hours",
                "payment_failures_90d", "autopay_enabled", "price_increase_last_6m",
            ]
            corr = portfolio_df[corr_cols].corr().round(2)
            fig_c = go.Figure(
                go.Heatmap(
                    z=corr.values,
                    x=list(corr.columns),
                    y=list(corr.index),
                    colorscale=[[0, "#2563EB"], [0.5, "#F8FAFC"], [1, "#EF4444"]],
                    zmin=-1,
                    zmax=1,
                    text=corr.values,
                    texttemplate="%{text:.2f}",
                    textfont=dict(size=9.5),
                    hovertemplate="<b>%{y} vs %{x}</b><br>Pearson r: %{z:.2f}<extra></extra>",
                )
            )
            layout_c = _base_layout(height=470, margin=dict(l=145, r=20, t=12, b=110))
            layout_c.update(xaxis=dict(tickangle=-35), yaxis=dict(autorange="reversed"))
            fig_c.update_layout(**layout_c)
            st.plotly_chart(fig_c, width="stretch", key="eda_corr")

    with t_dq:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw Staging Rows", f"{quality_report['initial_rows']:,}")
        m2.metric("Duplicates Dropped", f"{quality_report['duplicates_dropped']:,}")
        m3.metric("Invalid Rows Removed", f"{quality_report['rows_removed_total'] - quality_report['duplicates_dropped']:,}")
        m4.metric("Clean Modeling Rows", f"{quality_report['clean_rows']:,}")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="card-title">Missing Values Audit (Before Train-Only Pipeline Imputation)</div>', unsafe_allow_html=True)
            miss_rows = [
                {
                    "Column": col,
                    "Missing Count": info["count"],
                    "Missing %": info["pct"],
                    "Handling Strategy": quality_report.get("imputation_notes", {}).get(col, "Dropped if target/critical"),
                }
                for col, info in quality_report.get("missing_before", {}).items()
            ]
            if miss_rows:
                st.dataframe(pd.DataFrame(miss_rows), hide_index=True, width="stretch")
            else:
                st.success("No missing values detected.")

        st.markdown(
            """
            <div class="info-banner">
                <b>Leakage Prevention Guarantee:</b> The chronological split (Train Jan–Aug → Val Sep–Oct → Test Nov–Dec)
                is executed <i>strictly before</i> fitting any <code>SimpleImputer</code>, <code>StandardScaler</code>,
                <code>OrdinalEncoder</code>, or <code>OneHotEncoder</code>. Missingness indicator flags are created row-wise
                prior to median imputation.
            </div>
            """,
            unsafe_allow_html=True,
        )
