"""Retention Playbooks, SQLite Campaign Queue & Portfolio ROI Simulator view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import SEGMENTS
from src.database import create_retention_campaign, run_readonly_query, update_campaign_status
from src.recommendations import PLAYBOOKS, simulate_portfolio_roi
from ui.styles import format_currency, render_kpi_card, render_page_header


def render_retention_view(portfolio_df: pd.DataFrame) -> None:
    render_page_header(
        breadcrumb_parts=["Dashboard", "Intelligence", "Retention Playbooks"],
        title="Retention Playbooks & Campaigns",
        subtitle="Convert predicted churn risk into targeted, ROI-positive retention campaigns across Telecom, OTT, Banking, and SaaS workflows",
        badge_text="SQLite Backed",
        icon_svg="book",
    )

    tab_queue, tab_playbooks, tab_roi = st.tabs(["🚀 Active Campaigns", "📋 Playbook Library", "💰 ROI Simulator"])

    with tab_queue:
        camps_df = run_readonly_query(
            """
            SELECT campaign_id, campaign_name, segment_filter, risk_tier, playbook_title,
                   channel, target_count, total_arr_at_risk, estimated_cost,
                   expected_arr_saved, expected_roi_pct, status, created_at
            FROM retention_campaigns
            ORDER BY campaign_id DESC;
            """
        )
        if not camps_df.empty:
            k1, k2, k3, k4 = st.columns(4, gap="small")
            with k1:
                render_kpi_card("Campaigns Tracked", f"{len(camps_df)}", f"{int((camps_df['status']=='Active').sum())} active now", "🚀")
            with k2:
                render_kpi_card("Accounts Targeted", f"{int(camps_df['target_count'].sum()):,}", "Stored in campaign_members", "👥")
            with k3:
                render_kpi_card("Expected ARR Saved", format_currency(float(camps_df["expected_arr_saved"].sum())), "Across queued playbooks", "💰")
            with k4:
                avg_roi = float(camps_df["expected_roi_pct"].mean())
                render_kpi_card("Avg Expected ROI", f"{avg_roi:.0f}%", "Net save vs outreach cost", "📈")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown('<div class="card-title">Retention Campaign Registry (SQLite)</div>', unsafe_allow_html=True)
                st.dataframe(
                    camps_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "campaign_id": st.column_config.NumberColumn("ID", format="#%d", width="small"),
                        "total_arr_at_risk": st.column_config.NumberColumn("ARR at Risk", format="$%,.0f"),
                        "estimated_cost": st.column_config.NumberColumn("Est. Cost", format="$%,.0f"),
                        "expected_arr_saved": st.column_config.NumberColumn("Expected Save", format="$%,.0f"),
                        "expected_roi_pct": st.column_config.NumberColumn("ROI %", format="%.0f%%"),
                    },
                )

                u1, u2, u3 = st.columns([2.2, 1.2, 1.0], vertical_alignment="bottom")
                with u1:
                    sel_cid = st.selectbox(
                        "Inspect / Update Campaign",
                        camps_df["campaign_id"].tolist(),
                        format_func=lambda cid: f"#{cid} — {camps_df.loc[camps_df['campaign_id']==cid, 'campaign_name'].iloc[0]}",
                        key="ret_cid_sel",
                    )
                with u2:
                    new_stat = st.selectbox("New Status", ["Draft", "Active", "Paused", "Completed"], key="ret_new_status")
                with u3:
                    if st.button("Update Status", type="primary", width="stretch", key="ret_upd_btn"):
                        update_campaign_status(int(sel_cid), new_stat)
                        st.success(f"Campaign #{sel_cid} moved to {new_stat}.")
                        st.rerun()

                members = run_readonly_query(
                    """
                    SELECT m.customer_id, c.company_name, c.segment, c.service_type,
                           ROUND(m.churn_probability * 100.0, 1) AS churn_prob_pct,
                           m.arr_at_risk, m.recommended_action, m.outreach_status
                    FROM campaign_members m
                    JOIN customers c ON c.customer_id = m.customer_id
                    WHERE m.campaign_id = ?
                    ORDER BY m.arr_at_risk DESC;
                    """,
                    params=(int(sel_cid),),
                )
                with st.expander(f"View {len(members)} Enrolled Accounts for Campaign #{sel_cid}"):
                    st.dataframe(members, hide_index=True, width="stretch", height=260)
        else:
            st.info("No retention campaigns created yet. Create one below or from Churn Detector.")

        with st.container(border=True):
            st.markdown('<div class="card-title">+ Create Targeted Retention Campaign</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                name = st.text_input("Campaign Name", value="High-Risk Billing Recovery Sprint", key="ret_name")
                seg_f = st.selectbox("Segment Filter", ["All Segments"] + SEGMENTS, key="ret_seg")
            with c2:
                risk_f = st.selectbox("Risk Tier", ["High", "Medium"], key="ret_risk")
                pb_key = st.selectbox("Playbook", list(PLAYBOOKS.keys()), format_func=lambda k: PLAYBOOKS[k].title, key="ret_pb")
            with c3:
                top_n = st.number_input("Target Top N Accounts", 5, 250, 30, step=5, key="ret_n")
                st.write("")
                create_btn = st.button("Save Campaign to SQLite", type="primary", width="stretch", key="ret_create")
            if create_btn:
                sub = portfolio_df[portfolio_df["risk_tier"] == risk_f].copy()
                if seg_f != "All Segments":
                    sub = sub[sub["segment"] == seg_f]
                targets = sub.sort_values("annual_revenue_at_risk", ascending=False).head(int(top_n))
                if targets.empty:
                    st.warning("No matching accounts found.")
                else:
                    pb = PLAYBOOKS[pb_key]
                    est_cost = float(len(targets) * max(55.0, targets["annual_revenue"].mean() * 0.10))
                    est_saved = float(targets["annual_revenue_at_risk"].sum() * (pb.expected_lift_pct / 100.0))
                    new_id = create_retention_campaign(
                        campaign_name=name.strip() or "Retention Campaign",
                        segment_filter=seg_f,
                        risk_tier=risk_f,
                        playbook_title=pb.title,
                        channel=pb.channel,
                        members_df=targets,
                        estimated_cost=est_cost,
                        expected_arr_saved=est_saved,
                        status="Active",
                    )
                    st.success(f"Created Campaign #{new_id} with {len(targets)} accounts!")
                    st.rerun()

    with tab_playbooks:
        cols = st.columns(2, gap="small")
        for idx, pb in enumerate(PLAYBOOKS.values()):
            with cols[idx % 2]:
                steps_html = "".join(f'<div class="playbook-step">{s}</div>' for s in pb.action_steps)
                st.markdown(
                    f"""
                    <div class="playbook-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <div class="playbook-title">{pb.title}</div>
                            <span class="badge badge-info">SLA {pb.urgency}</span>
                        </div>
                        <div class="playbook-meta">Channel: <b>{pb.channel}</b> · Avg Retention Lift: <b>{pb.expected_lift_pct:.0f}%</b></div>
                        <div style="font-size:0.8rem;color:#475569;margin-bottom:8px;">{pb.trigger_summary}</div>
                        {steps_html}
                        <div style="font-size:0.73rem;color:#64748B;margin-top:10px;">
                            <b>Industry fit:</b> {pb.industry_examples}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_roi:
        with st.container(border=True):
            st.markdown('<div class="card-title">Retention Budget & ROI Simulator</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">Model expected annual savings when targeting top-risk accounts ranked by ARR at Risk</div>', unsafe_allow_html=True)
            r1, r2, r3 = st.columns(3)
            with r1:
                seg_roi = st.selectbox("Segment Scope", ["All Segments"] + SEGMENTS, key="roi_seg")
                top_pct = st.slider("Target Top % of Accounts (by ARR Risk)", 5, 50, 20, step=5, key="roi_pct")
            with r2:
                avg_cost = st.number_input("Avg Retention Cost / Account ($)", 20.0, 5000.0, 380.0, step=20.0, key="roi_cost")
            with r3:
                save_rate = st.slider("Expected Save Rate (%)", 10, 65, 35, step=5, key="roi_save")

            sub = portfolio_df if seg_roi == "All Segments" else portfolio_df[portfolio_df["segment"] == seg_roi]
            n_target = max(1, int(len(sub) * (top_pct / 100.0)))
            selected = sub.sort_values("annual_revenue_at_risk", ascending=False).head(n_target)
            arr_risk_total = float(selected["annual_revenue_at_risk"].sum())
            sim = simulate_portfolio_roi(arr_risk_total, n_target, avg_cost, save_rate)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accounts Targeted", f"{n_target:,}")
            m2.metric("Campaign Investment", format_currency(sim["total_cost"]))
            m3.metric("Expected ARR Saved", format_currency(sim["arr_saved"]))
            m4.metric("Net Value / ROI", format_currency(sim["net_gain"]), f"{sim['roi_pct']:.0f}% ROI")
