"""Model Performance Monitoring, Calibration, Slice Error Analysis & Drift Detection view."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS, DRIFT_BASELINE_PATH, TEST_PREDICTIONS_PATH
from src.database import log_monitoring_run, run_readonly_query
from src.monitoring import compute_threshold_profit_curve, evaluate_drift
from ui.charts import (
    _base_layout,
    fig_calibration_curve,
    fig_confusion_matrix,
    fig_drift_psi,
    fig_pr_curves,
    fig_profit_curve,
    fig_roc_curves,
)
from ui.styles import format_currency, render_kpi_card, render_page_header


def render_monitoring_view(portfolio_df: pd.DataFrame, metrics: dict) -> None:
    render_page_header(
        breadcrumb_parts=["Dashboard", "Monitoring & SQL", "Model Performance"],
        title="Model Performance & Drift Monitoring",
        subtitle="Rigorous out-of-time evaluation on held-out Nov–Dec 2026 cohort, bootstrapped 95% CIs, slice-based error analysis, calibration, PSI/KS drift checks, and profit-threshold optimization",
        badge_text=f"Champion: {metrics['champion_name']}",
        icon_svg="activity",
    )

    champ_name = metrics["champion_name"]
    champ_test = metrics["models"][champ_name]["test_metrics"]
    drift_test = metrics["drift_summary_test"]
    splits = metrics["splits"]

    # Top Summary KPIs
    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        ci = champ_test.get("roc_auc_ci95", [0, 0])
        render_kpi_card("Test ROC-AUC", f"{champ_test['roc_auc']:.4f}", f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]", "🎯")
    with k2:
        pr_ci = champ_test.get("pr_auc_ci95", [0, 0])
        render_kpi_card("Test PR-AUC", f"{champ_test['pr_auc']:.4f}", f"95% CI: [{pr_ci[0]:.3f}, {pr_ci[1]:.3f}]", "📊")
    with k3:
        render_kpi_card("F1 @ Optimal Thr", f"{champ_test['f1']:.4f}", f"Thr={champ_test['threshold']:.2f} · P={champ_test['precision']:.2f} R={champ_test['recall']:.2f}", "⚖️")
    with k4:
        render_kpi_card("Brier Score", f"{champ_test['brier_score']:.4f}", f"Log Loss: {champ_test['log_loss']:.4f}", "📐")
    with k5:
        d_col = "kpi-delta-good" if drift_test["overall_status"] == "Healthy" else "kpi-delta-bad"
        render_kpi_card(
            "Drift Health (PSI)",
            drift_test["overall_status"],
            f'<span class="{d_col}">Max PSI: {drift_test["max_psi"]:.3f}</span> · Bundle: {metrics["bundle_size_kb"]:.0f} KB',
            "🛡️",
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    t_bench, t_slice, t_drift, t_profit, t_log = st.tabs(
        [
            "🏆 Model Benchmark",
            "🔍 Slice Analysis",
            "🌊 Data & Prediction Drift",
            "💲 Threshold & Profit Curve",
            "🗓️ Monitoring History (SQL)",
        ]
    )

    with t_bench:
        # Comparison Table
        rows = []
        for mname, info in metrics["models"].items():
            tm = info["test_metrics"]
            rows.append(
                {
                    "Model": mname,
                    "Train AUC": info["train_roc_auc"],
                    "5-Fold CV AUC": info["cv_roc_auc_mean"],
                    "Val AUC": info["val_metrics"]["roc_auc"],
                    "Test ROC-AUC": tm["roc_auc"],
                    "Test PR-AUC": tm["pr_auc"],
                    "F1": tm["f1"],
                    "Precision": tm["precision"],
                    "Recall": tm["recall"],
                    "Brier": tm["brier_score"],
                    "Train (s)": info["train_time_s"],
                    "1-Row (ms)": info["single_latency_ms"],
                }
            )
        with st.container(border=True):
            st.markdown(
                f'<div class="card-title">Side-by-Side Comparison (Chronological Splits: Train {splits["train_rows"]:,} · Val {splits["val_rows"]:,} · Test {splits["test_rows"]:,})</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        c1, c2 = st.columns(2, gap="small")
        with c1:
            with st.container(border=True):
                st.markdown('<div class="card-title">ROC Curves (Held-Out Test)</div>', unsafe_allow_html=True)
                st.plotly_chart(fig_roc_curves(metrics["curves"], metrics["models"]), width="stretch", key="mon_roc")
        with c2:
            with st.container(border=True):
                st.markdown('<div class="card-title">Precision-Recall Curves (Held-Out Test)</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    fig_pr_curves(metrics["curves"], metrics["models"], splits["test_churn_pct"] / 100.0),
                    width="stretch",
                    key="mon_pr",
                )

        c3, c4 = st.columns(2, gap="small")
        with c3:
            with st.container(border=True):
                st.markdown('<div class="card-title">Probability Calibration Curve</div>', unsafe_allow_html=True)
                st.plotly_chart(fig_calibration_curve(metrics["curves"]), width="stretch", key="mon_cal")
        with c4:
            with st.container(border=True):
                sel_cm_model = st.selectbox("Confusion Matrix Model", list(metrics["models"].keys()), index=4, key="mon_cm_sel")
                cm_data = metrics["models"][sel_cm_model]["test_metrics"]["confusion_matrix"]
                st.plotly_chart(
                    fig_confusion_matrix(cm_data, title=f"{sel_cm_model} — Test Set (n={splits['test_rows']:,})"),
                    width="stretch",
                    key="mon_cm",
                )

    with t_slice:
        slice_df = pd.DataFrame(metrics["slice_analysis"])
        dim_sel = st.selectbox(
            "Slice Dimension",
            ["segment", "service_type", "contract_type", "tenure_band"],
            format_func=lambda x: x.replace("_", " ").title(),
            key="mon_slice_dim",
        )
        sub_s = slice_df[slice_df["dimension"] == dim_sel].sort_values("roc_auc", ascending=True)
        sc1, sc2 = st.columns([1.2, 1.0], gap="small")
        with sc1:
            with st.container(border=True):
                st.markdown(f'<div class="card-title">ROC-AUC & F1 by {dim_sel.replace("_"," ").title()}</div>', unsafe_allow_html=True)
                fig_s = go.Figure()
                fig_s.add_trace(
                    go.Bar(y=sub_s["slice"], x=sub_s["roc_auc"], orientation="h", name="ROC-AUC", marker_color=COLORS["primary"], text=[f"{v:.3f}" for v in sub_s["roc_auc"]], textposition="outside")
                )
                fig_s.add_trace(
                    go.Bar(y=sub_s["slice"], x=sub_s["f1"], orientation="h", name="F1", marker_color=COLORS["accent"], opacity=0.85)
                )
                layout_s = _base_layout(height=300, margin=dict(l=130, r=40, t=12, b=42))
                layout_s.update(barmode="group", xaxis=dict(range=[0, 1.08]), legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5))
                fig_s.update_layout(**layout_s)
                st.plotly_chart(fig_s, width="stretch", key="mon_slice_fig")
        with sc2:
            with st.container(border=True):
                st.markdown('<div class="card-title">Subpopulation Metrics Table</div>', unsafe_allow_html=True)
                st.dataframe(sub_s.drop(columns=["dimension"]), hide_index=True, width="stretch", height=300)

    with t_drift:
        baseline = json.loads(DRIFT_BASELINE_PATH.read_text(encoding="utf-8"))
        test_df = pd.read_csv(TEST_PREDICTIONS_PATH)

        ctrl1, ctrl2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
        with ctrl1:
            sim_shift = st.slider(
                "Stress-Test: Simulate Production Covariate Drift (σ shift)",
                min_value=0.0,
                max_value=1.2,
                value=0.0,
                step=0.15,
                help="0.00 = Real Q4 Nov–Dec test cohort vs Jan–Aug training reference.",
                key="drift_sim",
            )
        with ctrl2:
            log_drift_btn = st.button("Log Drift Check to SQLite", type="primary", width="stretch", key="drift_log_btn")

        live_drift_df, live_summary = evaluate_drift(
            baseline, test_df, test_df["churn_probability"].values, drift_multiplier=sim_shift
        )

        if log_drift_btn:
            log_monitoring_run(
                {
                    "model_name": champ_name,
                    "model_version": metrics["model_version"],
                    "dataset_split": f"drift_check_shift_{sim_shift:.2f}",
                    "sample_size": len(test_df),
                    "roc_auc": champ_test["roc_auc"],
                    "pr_auc": champ_test["pr_auc"],
                    "f1_score": champ_test["f1"],
                    "precision_score": champ_test["precision"],
                    "recall_score": champ_test["recall"],
                    "brier_score": champ_test["brier_score"],
                    "mean_psi": live_summary["mean_psi"],
                    "drift_status": live_summary["overall_status"],
                    "notes": f"Manual drift monitor check (stress shift={sim_shift:.2f}σ); pred PSI={live_summary['prediction_psi']}",
                }
            )
            st.success(f"Logged monitoring run ({live_summary['overall_status']}, max PSI={live_summary['max_psi']:.3f}).")

        dm1, dm2, dm3, dm4 = st.columns(4)
        dm1.metric("Overall Status", live_summary["overall_status"])
        dm2.metric("Mean Feature PSI", f"{live_summary['mean_psi']:.4f}")
        dm3.metric("Max Feature PSI", f"{live_summary['max_psi']:.4f}")
        dm4.metric("Prediction Prob PSI", f"{live_summary['prediction_psi']:.4f}")

        dc1, dc2 = st.columns([1.2, 1.0], gap="small")
        with dc1:
            with st.container(border=True):
                st.markdown('<div class="card-title">Feature Drift (PSI vs Training Baseline)</div>', unsafe_allow_html=True)
                st.plotly_chart(fig_drift_psi(live_drift_df), width="stretch", key="mon_drift_bar")
        with dc2:
            with st.container(border=True):
                st.markdown('<div class="card-title">PSI & Two-Sample KS Test Table</div>', unsafe_allow_html=True)
                st.dataframe(live_drift_df, hide_index=True, width="stretch", height=340)

    with t_profit:
        test_df = pd.read_csv(TEST_PREDICTIONS_PATH)
        p1, p2, p3 = st.columns(3)
        with p1:
            save_r = st.slider("Retention Save Rate (%)", 15, 60, 35, step=5, key="pf_save") / 100.0
        with p2:
            cost_pct = st.slider("Outreach / Offer Cost (% of ARR)", 5, 25, 12, step=1, key="pf_cost") / 100.0
        with p3:
            active_thr = st.slider("Active Probability Threshold", 0.15, 0.80, float(metrics["optimal_profit_threshold"]), step=0.05, key="pf_thr")

        curve_df = compute_threshold_profit_curve(
            test_df["churned"].values,
            test_df["churn_probability"].values,
            test_df["annual_revenue"].values,
            save_rate=save_r,
            offer_cost_pct=cost_pct,
        )
        # Find row closest to active threshold
        idx = int(np.argmin(np.abs(curve_df["threshold"].values - active_thr)))
        cur_row = curve_df.iloc[idx]
        best_row = curve_df.sort_values("net_profit", ascending=False).iloc[0]

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Net Value @ Active Thr", format_currency(float(cur_row["net_profit"])), f"{cur_row['flagged_pct']:.1f}% flagged")
        pm2.metric("Optimal Threshold", f"{best_row['threshold']:.2f}", f"Peak: {format_currency(float(best_row['net_profit']))}")
        pm3.metric("Precision / Recall", f"{cur_row['precision']:.2f} / {cur_row['recall']:.2f}")
        pm4.metric("F1 Score", f"{cur_row['f1']:.3f}")

        with st.container(border=True):
            st.markdown('<div class="card-title">Business Net Value vs Probability Threshold (Held-Out Test Cohort)</div>', unsafe_allow_html=True)
            st.plotly_chart(fig_profit_curve(curve_df, active_thr), width="stretch", key="mon_profit")

    with t_log:
        monthly_df = pd.DataFrame(metrics["monthly_monitoring"])
        with st.container(border=True):
            st.markdown('<div class="card-title">Rolling Monthly ROC-AUC & PR-AUC (Jan–Dec 2026)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Jan–Aug: 5-fold out-of-fold · Sep–Oct: Validation · Nov–Dec: True held-out Test</div>', unsafe_allow_html=True)
            fig_m = go.Figure()
            fig_m.add_trace(go.Scatter(x=monthly_df["month"], y=monthly_df["roc_auc"], name="ROC-AUC", mode="lines+markers", line=dict(color=COLORS["primary"], width=2.6)))
            fig_m.add_trace(go.Scatter(x=monthly_df["month"], y=monthly_df["pr_auc"], name="PR-AUC", mode="lines+markers", line=dict(color=COLORS["accent"], width=2.3)))
            fig_m.add_trace(go.Scatter(x=monthly_df["month"], y=monthly_df["f1"], name="F1 Score", mode="lines+markers", line=dict(color=COLORS["warning"], width=2.0, dash="dash")))
            layout_m = _base_layout(height=290, margin=dict(l=46, r=16, t=12, b=42))
            layout_m.update(yaxis=dict(range=[0.45, 1.0], showgrid=True, gridcolor="#E2E8F0", griddash="dot"), legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5))
            fig_m.update_layout(**layout_m)
            st.plotly_chart(fig_m, width="stretch", key="mon_rolling")

        runs_df = run_readonly_query(
            """
            SELECT run_id, run_timestamp, model_name, dataset_split, sample_size,
                   roc_auc, pr_auc, f1_score, brier_score, mean_psi, drift_status, notes
            FROM model_monitoring_runs
            ORDER BY run_id DESC;
            """
        )
        with st.container(border=True):
            st.markdown('<div class="card-title">SQLite Monitoring Audit Log (model_monitoring_runs)</div>', unsafe_allow_html=True)
            st.dataframe(runs_df, hide_index=True, width="stretch")
