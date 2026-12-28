"""Interactive read-only SQL Studio backed by normalized SQLite churn analytics database."""

from __future__ import annotations

import time

import streamlit as st

from src.database import get_table_inventory, load_saved_sql_queries, run_readonly_query
from ui.styles import render_page_header


def render_sql_studio() -> None:
    render_page_header(
        breadcrumb_parts=["Dashboard", "Monitoring & SQL", "SQL Studio"],
        title="SQL Analytics Studio",
        subtitle="Query the normalized SQLite churn database directly using read-only SELECT/WITH statements, CTEs, joins, and window functions",
        badge_text="Read-Only Safe Mode",
        icon_svg="db",
    )

    saved_queries = load_saved_sql_queries()
    inventory = get_table_inventory()

    left, right = st.columns([2.35, 1.0], gap="small")
    with right:
        with st.container(border=True):
            st.markdown('<div class="card-title">Database Schema Inventory</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Tables & analytical views in churn_analytics.db</div>', unsafe_allow_html=True)
            st.dataframe(inventory, hide_index=True, width="stretch", height=310)

    with left:
        with st.container(border=True):
            preset_names = list(saved_queries.keys())
            sel_preset = st.selectbox("Load Portfolio SQL Query", preset_names, key="sql_preset")
            default_sql = saved_queries[sel_preset]

            sql_text = st.text_area(
                "SQL Query (SELECT / WITH / PRAGMA only)",
                value=default_sql,
                height=240,
                key=f"sql_editor_{sel_preset[:3]}",
            )
            run_col, _ = st.columns([1.0, 2.6])
            run_clicked = run_col.button("▶ Run Query", type="primary", width="stretch", key="sql_run_btn")

        if run_clicked or "sql_last_df" not in st.session_state or st.session_state.get("sql_last_preset") != sel_preset:
            try:
                t0 = time.perf_counter()
                res_df = run_readonly_query(sql_text)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                st.session_state["sql_last_df"] = res_df
                st.session_state["sql_last_ms"] = elapsed_ms
                st.session_state["sql_last_preset"] = sel_preset
                st.session_state["sql_last_err"] = None
            except Exception as exc:
                st.session_state["sql_last_err"] = str(exc)

    if st.session_state.get("sql_last_err"):
        st.error(f"SQL Error: {st.session_state['sql_last_err']}")
    elif "sql_last_df" in st.session_state:
        res_df = st.session_state["sql_last_df"]
        ms = st.session_state.get("sql_last_ms", 0.0)
        with st.container(border=True):
            h1, h2 = st.columns([3.0, 1.0], vertical_alignment="center")
            h1.markdown(
                f'<div class="card-title">Query Results ({len(res_df):,} rows · {len(res_df.columns)} cols · {ms:.1f} ms)</div>',
                unsafe_allow_html=True,
            )
            h2.download_button(
                "↓ Export Results CSV",
                data=res_df.to_csv(index=False).encode("utf-8"),
                file_name="retainiq_sql_results.csv",
                mime="text/csv",
                width="stretch",
            )
            st.dataframe(res_df, hide_index=True, width="stretch", height=340)
