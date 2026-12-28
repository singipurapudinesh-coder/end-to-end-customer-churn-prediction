"""Custom light-mode SaaS CSS inspired by Lucidly Churn Detector."""

from __future__ import annotations

import streamlit as st


def inject_global_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: #0F172A;
        }

        /* Hide default Streamlit chrome slightly while preserving sidebar toggle */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(248, 250, 252, 0.85);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid #E2E8F0;
            height: 3.1rem;
        }

        .stApp {
            background-color: #F8FAFC;
        }

        .block-container {
            padding-top: 1.65rem;
            padding-bottom: 2.5rem;
            padding-left: 2.0rem;
            padding-right: 2.0rem;
            max-width: 1460px;
        }

        /* Sidebar aesthetic */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.0rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }

        .brand-row {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 6px 6px 14px 6px;
            border-bottom: 1px solid #F1F5F9;
            margin-bottom: 10px;
        }
        .brand-name {
            font-size: 1.25rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #0F172A;
            line-height: 1.1;
        }
        .brand-sub {
            font-size: 0.68rem;
            font-weight: 500;
            color: #64748B;
            letter-spacing: 0.01em;
        }

        .nav-section-label {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin: 12px 0 4px 8px;
        }

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] div.stButton > button {
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            background: transparent;
            border: 1px solid transparent;
            color: #475569;
            font-size: 0.87rem;
            font-weight: 500;
            padding: 0.46rem 0.72rem;
            border-radius: 8px;
            margin-bottom: 2px;
            box-shadow: none;
            transition: all 0.14s ease;
        }
        section[data-testid="stSidebar"] div.stButton > button:hover {
            background: #F1F5F9;
            color: #0F172A;
            border-color: #E2E8F0;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background: #EEF2FF !important;
            color: #1D4ED8 !important;
            border: 1px solid #DBEAFE !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {
            background: #E0E7FF !important;
        }

        /* Page breadcrumb & title */
        .breadcrumb {
            font-size: 0.78rem;
            color: #64748B;
            margin-bottom: 4px;
            font-weight: 500;
        }
        .breadcrumb span.active {
            color: #0F172A;
            font-weight: 600;
        }
        .page-title-row {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 2px;
        }
        .page-title {
            font-size: 1.72rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.2;
        }
        .agent-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 3px 10px;
            border-radius: 999px;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            font-size: 0.72rem;
            font-weight: 600;
            color: #334155;
        }
        .agent-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            display: inline-block;
        }
        .page-subtitle {
            font-size: 0.88rem;
            color: #64748B;
            margin-top: 2px;
            margin-bottom: 14px;
        }

        /* Toolbar white card feel */
        .toolbar-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        /* Sentinel AI red-tinted insight callout banner */
        .sentinel-banner {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-radius: 10px;
            padding: 11px 16px;
            margin-bottom: 16px;
            font-size: 0.84rem;
            line-height: 1.45;
            color: #7F1D1D;
            display: flex;
            align-items: flex-start;
            gap: 10px;
        }
        .sentinel-banner strong {
            color: #991B1B;
            font-weight: 700;
        }

        .info-banner {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 10px;
            padding: 11px 16px;
            margin-bottom: 14px;
            font-size: 0.84rem;
            line-height: 1.45;
            color: #1E3A8A;
        }

        /* KPI cards matching screenshot */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 15px 17px 14px 17px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
            min-height: 116px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        .kpi-card:hover {
            border-color: #CBD5E1;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        .kpi-label {
            font-size: 0.79rem;
            font-weight: 500;
            color: #475569;
        }
        .kpi-icon {
            font-size: 0.95rem;
            color: #94A3B8;
            line-height: 1;
        }
        .kpi-value {
            font-size: 1.72rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.025em;
            line-height: 1.1;
            margin-bottom: 5px;
        }
        .kpi-foot {
            font-size: 0.74rem;
            color: #64748B;
            font-weight: 500;
        }
        .kpi-delta-good {
            color: #059669;
            font-weight: 600;
        }
        .kpi-delta-bad {
            color: #DC2626;
            font-weight: 600;
        }

        /* Chart & Section Cards */
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            margin-bottom: 14px;
        }
        .card-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 2px 0;
            letter-spacing: -0.015em;
        }
        .card-subtitle {
            font-size: 0.76rem;
            color: #64748B;
            margin: 0 0 8px 0;
        }

        /* Subtle pill badges */
        .badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .badge-high { background: #FEF2F2; color: #DC2626; border-color: #FECACA; }
        .badge-medium { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }
        .badge-low { background: #ECFDF5; color: #059669; border-color: #A7F3D0; }
        .badge-info { background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }
        .badge-purple { background: #F5F3FF; color: #6D28D9; border-color: #DDD6FE; }

        /* Action button styling */
        div[data-testid="stButton"] > button[kind="primary"] {
            background: #2563EB;
            border: 1px solid #2563EB;
            color: #FFFFFF;
            border-radius: 8px;
            font-weight: 600;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background: #1D4ED8;
            border-color: #1D4ED8;
        }
        /* Purple AI Explain button helper container */
        .purple-btn div[data-testid="stButton"] > button {
            background: linear-gradient(135deg, #7C3AED 0%, #6366F1 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 6px rgba(124, 58, 237, 0.28) !important;
        }
        .purple-btn div[data-testid="stButton"] > button:hover {
            opacity: 0.93 !important;
        }

        /* Secondary white outline buttons */
        div[data-testid="stDownloadButton"] > button,
        .main-area div[data-testid="stButton"] > button[kind="secondary"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            color: #0F172A;
            border-radius: 8px;
            font-weight: 500;
        }

        /* Streamlit native dataframe crisp border */
        div[data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow: hidden;
            background: #FFFFFF;
        }

        /* Clean Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.86rem;
            color: #64748B;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #2563EB !important;
        }

        /* Playbook cards */
        .playbook-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px;
            height: 100%;
            margin-bottom: 12px;
        }
        .playbook-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 4px;
        }
        .playbook-meta {
            font-size: 0.74rem;
            color: #64748B;
            margin-bottom: 10px;
        }
        .playbook-step {
            font-size: 0.81rem;
            color: #334155;
            margin: 4px 0;
            padding-left: 10px;
            border-left: 2px solid #DBEAFE;
        }

        /* Compact sidebar footer status card */
        .sidebar-status {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 10px 12px;
            margin-top: 14px;
            font-size: 0.74rem;
            color: #475569;
        }
        .sidebar-status .status-title {
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 3px;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    breadcrumb_parts: list[str],
    title: str,
    subtitle: str,
    badge_text: str | None = None,
    icon_svg: str = "shield",
) -> None:
    crumbs = " &nbsp;→&nbsp; ".join(
        f'<span class="active">{p}</span>' if i == len(breadcrumb_parts) - 1 else p
        for i, p in enumerate(breadcrumb_parts)
    )
    icons = {
        "shield": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
        "grid": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>',
        "users": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
        "activity": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
        "zap": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
        "db": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
        "book": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1E293B" stroke-width="2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    }
    svg = icons.get(icon_svg, icons["shield"])
    pill = (
        f'<span class="agent-pill"><span class="agent-dot"></span>{badge_text}</span>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="breadcrumb">{crumbs}</div>
        <div class="page-title-row">{svg}<h1 class="page-title">{title}</h1>{pill}</div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    foot_html: str,
    icon_char: str = "•",
) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-icon">{icon_char}</span>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-foot">{foot_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_currency(amount: float, compact: bool = True) -> str:
    if compact:
        abs_v = abs(amount)
        sign = "-" if amount < 0 else ""
        if abs_v >= 1_000_000:
            return f"{sign}${abs_v / 1_000_000:.2f}M"
        if abs_v >= 1_000:
            return f"{sign}${abs_v / 1_000:.1f}K"
        return f"{sign}${abs_v:,.0f}"
    return f"${amount:,.0f}"
