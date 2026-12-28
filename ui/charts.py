"""Clean, light-mode Plotly figure builders matching the RetainIQ design system."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import COLORS, RISK_COLORS

_FONT = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _base_layout(height: int = 300, margin: dict | None = None) -> dict:
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=_FONT, color=COLORS["text_secondary"], size=12),
        margin=margin or dict(l=16, r=16, t=18, b=26),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=COLORS["border"],
            font=dict(family=_FONT, color=COLORS["text"], size=12),
        ),
    )


def fig_risk_distribution(df: pd.DataFrame) -> go.Figure:
    """Clean Risk Distribution pie/donut chart mirroring screenshot."""
    order = ["High", "Medium", "Low"]
    counts = df["risk_tier"].value_counts()
    vals = [int(counts.get(k, 0)) for k in order]
    colors = [RISK_COLORS[k] for k in order]

    fig = go.Figure(
        go.Pie(
            labels=order,
            values=vals,
            hole=0.0,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="value",
            textposition="outside",
            textfont=dict(size=13, color=COLORS["text_secondary"], family=_FONT),
            hovertemplate="<b>%{label} Risk</b><br>Accounts: %{value:,}<br>Share: %{percent}<extra></extra>",
            sort=False,
        )
    )
    layout = _base_layout(height=285, margin=dict(l=20, r=20, t=22, b=32))
    layout.update(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color=COLORS["text_secondary"]),
        ),
    )
    fig.update_layout(**layout)
    return fig


def fig_arr_at_risk_by_segment(df: pd.DataFrame) -> go.Figure:
    """ARR at Risk bar chart in crisp coral red matching screenshot."""
    seg_order = ["Enterprise", "Mid-Market", "SMB"]
    grouped = df.groupby("segment")["annual_revenue_at_risk"].sum()
    y_vals = [float(grouped.get(s, 0.0)) for s in seg_order]

    fig = go.Figure(
        go.Bar(
            x=seg_order,
            y=y_vals,
            marker=dict(color=COLORS["danger"], line=dict(width=0), opacity=0.92),
            text=[f"${v/1e6:.2f}M" if v >= 1e6 else f"${v/1e3:.0f}K" for v in y_vals],
            textposition="outside",
            textfont=dict(size=11, color=COLORS["text_secondary"]),
            hovertemplate="<b>%{x}</b><br>ARR at Risk: $%{y:,.0f}<extra></extra>",
            width=0.62,
        )
    )
    layout = _base_layout(height=285, margin=dict(l=52, r=16, t=26, b=36))
    layout.update(
        xaxis=dict(
            showgrid=False,
            linecolor=COLORS["border"],
            tickfont=dict(size=12, color=COLORS["text_secondary"]),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=True,
            zerolinecolor=COLORS["border"],
            tickprefix="$",
            tickformat=".2s",
            range=[0, max(y_vals, default=1) * 1.22],
        ),
        bargap=0.28,
    )
    fig.update_layout(**layout)
    return fig


def fig_churn_probability_trend(monthly_df: pd.DataFrame) -> go.Figure:
    """Actual vs Predicted churn probability trend with 3-month linear/seasonal forecast."""
    m = monthly_df.sort_values("month").copy()
    labels = pd.to_datetime(m["month"] + "-01").dt.strftime("%b").tolist()
    actual = m["actual_churn_rate_pct"].values
    pred = m["predicted_churn_rate_pct"].values

    # Simple 3-month forward forecast from recent rolling slope (Q1 2027)
    x_idx = np.arange(len(pred))
    slope, intercept = np.polyfit(x_idx[-6:], pred[-6:], 1)
    future_labels = ["Jan '27", "Feb '27", "Mar '27"]
    future_vals = [round(float(np.clip(intercept + slope * (len(pred) - 1 + i) + 0.4 * np.sin(i), 8.0, 45.0)), 2) for i in range(1, 4)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=actual,
            name="Actual Churn %",
            mode="lines+markers",
            line=dict(color=COLORS["danger"], width=2.8),
            marker=dict(size=6, color=COLORS["danger"], line=dict(color="#FFFFFF", width=1.2)),
            hovertemplate="<b>%{x}</b><br>Actual: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels + future_labels,
            y=list(pred) + future_vals,
            name="Predicted / Forecast %",
            mode="lines+markers",
            line=dict(color=COLORS["warning"], width=2.3, dash="dash"),
            marker=dict(size=5.5, color=COLORS["warning"]),
            hovertemplate="<b>%{x}</b><br>Predicted: %{y:.1f}%<extra></extra>",
        )
    )
    max_y = max(list(actual) + list(pred) + future_vals + [25.0]) * 1.25
    layout = _base_layout(height=285, margin=dict(l=40, r=14, t=18, b=42))
    layout.update(
        xaxis=dict(showgrid=False, linecolor=COLORS["border"], tickangle=-25),
        yaxis=dict(
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            ticksuffix="%",
            range=[0, max_y],
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
        hovermode="x unified",
    )
    fig.update_layout(**layout)
    return fig


def fig_driver_contributions(drivers: list[dict], height: int = 320, title: str = "") -> go.Figure:
    """Horizontal bar chart showing local SHAP + LR driver contributions."""
    d_sorted = sorted(drivers, key=lambda r: abs(r["contribution"]))
    labels = [r["label"] for r in d_sorted]
    vals = [r["contribution"] for r in d_sorted]
    colors = [COLORS["danger"] if v > 0 else COLORS["success"] for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, opacity=0.9),
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            textfont=dict(size=11, color=COLORS["text_secondary"]),
            hovertemplate="<b>%{y}</b><br>Hybrid Log-Odds Impact: %{x:+.4f}<extra></extra>",
        )
    )
    max_abs = max([abs(v) for v in vals] + [0.1]) * 1.32
    layout = _base_layout(height=height, margin=dict(l=160, r=42, t=28 if title else 12, b=34))
    layout.update(
        title=dict(text=title, font=dict(size=13, color=COLORS["text"])) if title else None,
        xaxis=dict(
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=True,
            zerolinecolor="#94A3B8",
            zerolinewidth=1.2,
            range=[-max_abs, max_abs],
            title=dict(text="← Reduces Churn Risk | Increases Churn Risk →", font=dict(size=11)),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=11.5, color=COLORS["text"])),
    )
    fig.update_layout(**layout)
    return fig


def fig_gauge_probability(prob: float, title: str = "Predicted Churn Probability") -> go.Figure:
    """Clean radial gauge for live single-customer prediction."""
    color = COLORS["danger"] if prob >= 0.60 else (COLORS["warning"] if prob >= 0.30 else COLORS["success"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100.0, 1),
            number=dict(suffix="%", font=dict(size=38, color=COLORS["text"], family=_FONT)),
            title=dict(text=title, font=dict(size=13, color=COLORS["text_secondary"], family=_FONT)),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=COLORS["border"], ticksuffix="%"),
                bar=dict(color=color, thickness=0.28),
                bgcolor="#F1F5F9",
                borderwidth=0,
                steps=[
                    dict(range=[0, 30], color="#ECFDF5"),
                    dict(range=[30, 60], color="#FFFBEB"),
                    dict(range=[60, 100], color="#FEF2F2"),
                ],
                threshold=dict(line=dict(color=COLORS["text"], width=2.5), thickness=0.75, value=prob * 100.0),
            ),
        )
    )
    fig.update_layout(**_base_layout(height=255, margin=dict(l=24, r=24, t=42, b=12)))
    return fig


def fig_global_importance(imp_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Global hybrid SHAP + LR importance bar chart."""
    top = imp_df.head(top_n).sort_values("hybrid_importance_pct", ascending=True)
    colors = [COLORS["danger"] if d == "Increases Risk" else COLORS["primary"] for d in top["direction"]]
    fig = go.Figure(
        go.Bar(
            x=top["hybrid_importance_pct"],
            y=top["label"],
            orientation="h",
            marker=dict(color=colors, opacity=0.9),
            text=[f"{v:.1f}%" for v in top["hybrid_importance_pct"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Hybrid Share: %{x:.2f}%<br>Direction: %{customdata}<extra></extra>",
            customdata=top["direction"],
        )
    )
    max_x = float(top["hybrid_importance_pct"].max()) * 1.25 if not top.empty else 20.0
    layout = _base_layout(height=max(320, top_n * 27), margin=dict(l=175, r=42, t=14, b=32))
    layout.update(
        xaxis=dict(showgrid=True, gridcolor="#E2E8F0", griddash="dot", ticksuffix="%", range=[0, max_x]),
        yaxis=dict(showgrid=False, tickfont=dict(size=11.5, color=COLORS["text"])),
    )
    fig.update_layout(**layout)
    return fig


def fig_roc_curves(curves: dict, models_meta: dict) -> go.Figure:
    palette = {
        "Hybrid Sentinel (XGB + LR)": COLORS["accent"],
        "XGBoost": COLORS["primary"],
        "Random Forest": COLORS["success"],
        "Logistic Regression": COLORS["warning"],
    }
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (AUC=0.500)",
            line=dict(color="#94A3B8", dash="dot", width=1.4),
        )
    )
    for name, c in curves.items():
        auc_val = models_meta.get(name, {}).get("test_metrics", {}).get("roc_auc", 0.0)
        fig.add_trace(
            go.Scatter(
                x=c["fpr"],
                y=c["tpr"],
                mode="lines",
                name=f"{name} ({auc_val:.3f})",
                line=dict(
                    color=palette.get(name, COLORS["primary"]),
                    width=2.8 if "Hybrid" in name else 1.9,
                ),
            )
        )
    layout = _base_layout(height=320, margin=dict(l=46, r=16, t=16, b=52))
    layout.update(
        xaxis=dict(title="False Positive Rate", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, 1]),
        yaxis=dict(title="True Positive Rate", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, 1.02]),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5, font=dict(size=11)),
    )
    fig.update_layout(**layout)
    return fig


def fig_pr_curves(curves: dict, models_meta: dict, baseline_rate: float) -> go.Figure:
    palette = {
        "Hybrid Sentinel (XGB + LR)": COLORS["accent"],
        "XGBoost": COLORS["primary"],
        "Random Forest": COLORS["success"],
        "Logistic Regression": COLORS["warning"],
    }
    fig = go.Figure()
    fig.add_hline(
        y=baseline_rate,
        line_dash="dot",
        line_color="#94A3B8",
        annotation_text=f"Baseline ({baseline_rate:.2f})",
        annotation_position="bottom right",
    )
    for name, c in curves.items():
        pr_auc = models_meta.get(name, {}).get("test_metrics", {}).get("pr_auc", 0.0)
        fig.add_trace(
            go.Scatter(
                x=c["recall"],
                y=c["precision"],
                mode="lines",
                name=f"{name} ({pr_auc:.3f})",
                line=dict(
                    color=palette.get(name, COLORS["primary"]),
                    width=2.8 if "Hybrid" in name else 1.9,
                ),
            )
        )
    layout = _base_layout(height=320, margin=dict(l=46, r=16, t=16, b=52))
    layout.update(
        xaxis=dict(title="Recall", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, 1]),
        yaxis=dict(title="Precision", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, 1.02]),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5, font=dict(size=11)),
    )
    fig.update_layout(**layout)
    return fig


def fig_calibration_curve(curves: dict) -> go.Figure:
    palette = {
        "Hybrid Sentinel (XGB + LR)": COLORS["accent"],
        "XGBoost": COLORS["primary"],
        "Random Forest": COLORS["success"],
        "Logistic Regression": COLORS["warning"],
    }
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(color="#94A3B8", dash="dot", width=1.4),
        )
    )
    for name, c in curves.items():
        fig.add_trace(
            go.Scatter(
                x=c["cal_pred"],
                y=c["cal_true"],
                mode="lines+markers",
                name=name,
                line=dict(color=palette.get(name, COLORS["primary"]), width=2.4 if "Hybrid" in name else 1.7),
                marker=dict(size=6),
            )
        )
    layout = _base_layout(height=310, margin=dict(l=46, r=16, t=16, b=52))
    layout.update(
        xaxis=dict(title="Mean Predicted Probability", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, 1]),
        yaxis=dict(title="Observed Churn Fraction", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, 1]),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
    )
    fig.update_layout(**layout)
    return fig


def fig_confusion_matrix(cm: list[list[int]], title: str = "Confusion Matrix") -> go.Figure:
    z = np.array(cm)
    labels = [["TN<br>" + f"{z[0,0]:,}", "FP<br>" + f"{z[0,1]:,}"], ["FN<br>" + f"{z[1,0]:,}", "TP<br>" + f"{z[1,1]:,}"]]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred Retained (0)", "Pred Churn (1)"],
            y=["Actual Retained (0)", "Actual Churn (1)"],
            colorscale=[[0, "#F8FAFC"], [0.45, "#DBEAFE"], [1, "#2563EB"]],
            showscale=False,
            text=labels,
            texttemplate="%{text}",
            textfont=dict(size=14, color=COLORS["text"]),
            hovertemplate="<b>%{y} vs %{x}</b><br>Count: %{z:,}<extra></extra>",
        )
    )
    layout = _base_layout(height=280, margin=dict(l=120, r=20, t=34, b=36))
    layout.update(
        title=dict(text=title, font=dict(size=13, color=COLORS["text"])),
        yaxis=dict(autorange="reversed"),
    )
    fig.update_layout(**layout)
    return fig


def fig_drift_psi(drift_df: pd.DataFrame) -> go.Figure:
    d = drift_df.sort_values("psi", ascending=True)
    color_map = {"Healthy": COLORS["success"], "Warning": COLORS["warning"], "Alert": COLORS["danger"]}
    colors = [color_map.get(s, COLORS["primary"]) for s in d["status"]]
    fig = go.Figure(
        go.Bar(
            x=d["psi"],
            y=d["feature"],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.3f}" for v in d["psi"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>PSI: %{x:.4f}<br>Status: %{customdata}<extra></extra>",
            customdata=d["status"],
        )
    )
    fig.add_vline(x=0.10, line_dash="dash", line_color=COLORS["warning"], annotation_text="Warn 0.10", annotation_position="top")
    fig.add_vline(x=0.25, line_dash="dash", line_color=COLORS["danger"], annotation_text="Alert 0.25", annotation_position="top")
    max_x = max(float(d["psi"].max()) * 1.3, 0.30) if not d.empty else 0.30
    layout = _base_layout(height=340, margin=dict(l=155, r=32, t=28, b=32))
    layout.update(
        xaxis=dict(title="Population Stability Index (PSI)", showgrid=True, gridcolor="#E2E8F0", griddash="dot", range=[0, max_x]),
        yaxis=dict(showgrid=False),
    )
    fig.update_layout(**layout)
    return fig


def fig_profit_curve(curve_df: pd.DataFrame, active_thr: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["net_profit"],
            mode="lines+markers",
            name="Net Value Saved ($)",
            line=dict(color=COLORS["primary"], width=2.8),
            marker=dict(size=5),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
            hovertemplate="Threshold: %{x:.2f}<br>Net Value: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["arr_saved"],
            mode="lines",
            name="Gross ARR Saved ($)",
            line=dict(color=COLORS["success"], width=1.8, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["campaign_spend"],
            mode="lines",
            name="Campaign Spend ($)",
            line=dict(color=COLORS["danger"], width=1.8, dash="dash"),
        )
    )
    fig.add_vline(x=active_thr, line_dash="solid", line_color=COLORS["accent"], line_width=2, annotation_text=f"Active ({active_thr:.2f})")
    layout = _base_layout(height=315, margin=dict(l=54, r=16, t=20, b=50))
    layout.update(
        xaxis=dict(title="Decision Probability Threshold", showgrid=True, gridcolor="#E2E8F0", griddash="dot"),
        yaxis=dict(title="USD ($)", tickprefix="$", tickformat=".2s", showgrid=True, gridcolor="#E2E8F0", griddash="dot"),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
        hovermode="x unified",
    )
    fig.update_layout(**layout)
    return fig
