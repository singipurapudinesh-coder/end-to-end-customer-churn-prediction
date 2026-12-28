"""Driver-aware customer retention playbook & ROI recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import (
    DEFAULT_RETENTION_MAX_COST,
    DEFAULT_RETENTION_MIN_COST,
    DEFAULT_RETENTION_OFFER_COST_PCT,
    DEFAULT_SAVE_RATE,
)


@dataclass(frozen=True)
class RetentionPlaybook:
    key: str
    title: str
    channel: str
    urgency: str
    trigger_summary: str
    action_steps: tuple[str, ...]
    expected_lift_pct: float
    cost_multiplier: float
    industry_examples: str


PLAYBOOKS: dict[str, RetentionPlaybook] = {
    "billing_recovery": RetentionPlaybook(
        key="billing_recovery",
        title="Auto-Pay Switch & Billing Recovery",
        channel="In-App + SMS / Email",
        urgency="24h",
        trigger_summary="Payment failures or manual invoicing friction driving involuntary churn risk.",
        action_steps=(
            "Trigger smart payment retry link with UPI / Card Auto-Pay one-click setup.",
            "Offer a 5% billing-cycle waiver or grace window for switching to Auto-Pay.",
            "Send billing transparency summary prior to next invoice date.",
        ),
        expected_lift_pct=42.0,
        cost_multiplier=0.05,
        industry_examples="Airtel/Jio postpaid, Netflix card retries, Bank EMI auto-debit",
    ),
    "annual_lockin": RetentionPlaybook(
        key="annual_lockin",
        title="Annual Contract Migration Offer",
        channel="Email + CSM Follow-up",
        urgency="48h",
        trigger_summary="Month-to-month flexibility combined with approaching renewal window.",
        action_steps=(
            "Pitch 12-month plan with 12–15% loyalty discount or 1 complimentary month.",
            "Highlight cumulative ROI and total value realized over current tenure.",
            "Include frictionless zero-downtime upgrade / renewal confirmation link.",
        ),
        expected_lift_pct=36.0,
        cost_multiplier=0.14,
        industry_examples="SaaS annual commits, Jio/Airtel yearly prepaid bundles, OTT annual passes",
    ),
    "support_rescue": RetentionPlaybook(
        key="support_rescue",
        title="Priority Support Escalation & Fix",
        channel="CSM Call + Tech Lead",
        urgency="24h",
        trigger_summary="Elevated support tickets, slow resolution times, or detractor NPS.",
        action_steps=(
            "Assign a named Tier-2 engineer to close open/recurring issues within 24 hours.",
            "Proactively issue service credit SLA apology with root-cause postmortem.",
            "Schedule 7-day follow-up NPS pulse check to verify issue closure.",
        ),
        expected_lift_pct=40.0,
        cost_multiplier=0.10,
        industry_examples="Broadband outage recovery, Enterprise SaaS P1 escalation, Banking dispute desk",
    ),
    "exec_qbr": RetentionPlaybook(
        key="exec_qbr",
        title="Executive QBR & Value Realization",
        channel="CSM Call + Exec Sponsor",
        urgency="24h",
        trigger_summary="High-ARR account with declining health score or sharp usage contraction.",
        action_steps=(
            "Convene executive sponsor check-in with customized Value Realization report.",
            "Run hands-on feature enablement workshop for under-utilized teams/seats.",
            "Agree on 60-day joint success plan with measurable KPI milestones.",
        ),
        expected_lift_pct=38.0,
        cost_multiplier=0.12,
        industry_examples="B2B Enterprise SaaS renewals, Corporate Banking RM reviews, Enterprise Fiber",
    ),
    "usage_reengagement": RetentionPlaybook(
        key="usage_reengagement",
        title="Usage Re-Engagement & Enablement",
        channel="In-App + Personalized Email",
        urgency="7d",
        trigger_summary="Low login frequency, falling 3M usage trend, or poor seat utilization.",
        action_steps=(
            "Send personalized 'What You're Missing' digest tailored to unused high-value features.",
            "Launch guided 3-minute onboarding refresher or curated content recommendations.",
            "Provide bonus data/content/credits for returning within 7 days.",
        ),
        expected_lift_pct=30.0,
        cost_multiplier=0.06,
        industry_examples="Netflix recommendations, Digital banking cashback nudges, Telecom app perks",
    ),
    "price_rightsize": RetentionPlaybook(
        key="price_rightsize",
        title="Plan Right-Sizing & Value Bundle",
        channel="Email + Sales Specialist",
        urgency="72h",
        trigger_summary="Recent price increase sensitivity or low utilization vs monthly spend.",
        action_steps=(
            "Offer tailored right-sized tier so customer sees higher value-per-dollar immediately.",
            "Bundle priority add-on (security, OTT perk, family line) at zero extra fee for 6 months.",
            "Freeze pricing for next 2 billing cycles upon plan confirmation.",
        ),
        expected_lift_pct=34.0,
        cost_multiplier=0.11,
        industry_examples="Airtel Black bundles, Streaming ad-supported tier saves, Card fee waivers",
    ),
}


def estimate_action_economics(
    annual_revenue: float,
    churn_probability: float,
    playbook: RetentionPlaybook,
    save_rate_override: float | None = None,
) -> dict[str, float]:
    """Compute realistic retention cost, expected ARR saved, and net ROI."""
    arr_at_risk = float(annual_revenue) * float(churn_probability)
    raw_cost = max(
        DEFAULT_RETENTION_MIN_COST,
        min(
            DEFAULT_RETENTION_MAX_COST,
            annual_revenue * DEFAULT_RETENTION_OFFER_COST_PCT * (playbook.cost_multiplier / 0.12),
        ),
    )
    lift = (save_rate_override if save_rate_override is not None else playbook.expected_lift_pct / 100.0)
    expected_saved = arr_at_risk * lift
    net_value = expected_saved - raw_cost
    roi_pct = (net_value / raw_cost * 100.0) if raw_cost > 0 else 0.0
    return {
        "arr_at_risk": round(arr_at_risk, 2),
        "estimated_cost": round(raw_cost, 2),
        "expected_arr_saved": round(expected_saved, 2),
        "net_value": round(net_value, 2),
        "expected_roi_pct": round(roi_pct, 1),
    }


def recommend_for_customer(row: dict, churn_probability: float, top_drivers: list[dict] | None = None) -> dict:
    """Return primary & secondary retention playbooks plus a personalized outreach draft."""
    arr = float(row.get("annual_revenue") or (float(row.get("monthly_charges", 0.0)) * 12.0))
    segment = str(row.get("segment", "SMB"))
    contract = str(row.get("contract_type", "Month-to-month"))
    pay_fails = float(row.get("payment_failures_90d", 0) or 0)
    autopay = int(row.get("autopay_enabled", 1) or 0)
    tickets = float(row.get("support_tickets_90d", 0) or 0)
    res_hrs = float(row.get("avg_resolution_hours", 16) or 16)
    nps = row.get("nps_score")
    nps_val = float(nps) if nps is not None and str(nps) != "nan" else 7.0
    health = float(row.get("health_score", 65) or 65)
    usage_trend = float(row.get("usage_trend_3m_pct", 0) or 0)
    seat_util = float(row.get("seat_utilization_pct", 65) or 65)
    login_days = float(row.get("days_since_last_login", 5) or 5)
    price_inc = int(row.get("price_increase_last_6m", 0) or 0)

    # Score each playbook against account risk signals
    scores: dict[str, float] = {k: 0.0 for k in PLAYBOOKS}
    scores["billing_recovery"] += 3.2 * (pay_fails >= 1) + 2.0 * (pay_fails >= 2) + 1.4 * (autopay == 0)
    scores["support_rescue"] += 2.6 * (tickets >= 3) + 1.8 * (res_hrs >= 32) + 2.0 * (nps_val <= 5)
    scores["exec_qbr"] += (
        2.8 * (segment == "Enterprise")
        + 1.8 * (arr >= 12000)
        + 1.8 * (health < 55)
        + 1.2 * (usage_trend < -15)
    )
    scores["annual_lockin"] += 2.6 * (contract == "Month-to-month") + 1.4 * (float(row.get("days_to_renewal", 90) or 90) <= 45)
    scores["usage_reengagement"] += 2.0 * (login_days >= 14) + 2.2 * (usage_trend < -10) + 1.6 * (seat_util < 45)
    scores["price_rightsize"] += 2.4 * (price_inc == 1) + 1.6 * (seat_util < 50)

    # Boost based on SHAP / linear top positive risk drivers if supplied
    if top_drivers:
        driver_names = " ".join(str(d.get("feature", "")).lower() for d in top_drivers if d.get("contribution", 0) > 0)
        if "payment" in driver_names or "autopay" in driver_names:
            scores["billing_recovery"] += 1.8
        if "ticket" in driver_names or "resolution" in driver_names or "nps" in driver_names:
            scores["support_rescue"] += 1.6
        if "contract" in driver_names or "renewal" in driver_names:
            scores["annual_lockin"] += 1.5
        if "usage" in driver_names or "login" in driver_names or "engagement" in driver_names:
            scores["usage_reengagement"] += 1.5
        if "price" in driver_names or "charge" in driver_names:
            scores["price_rightsize"] += 1.4
        if "health" in driver_names:
            scores["exec_qbr"] += 1.2

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    primary = PLAYBOOKS[ranked[0][0]]
    secondary = PLAYBOOKS[ranked[1][0]]

    # Low-risk customers get lightweight loyalty touch instead of heavy incentive
    if churn_probability < 0.30:
        primary_title = "Standard Nurture & Upsell Check-in"
        urgency = "30d"
        econ = {
            "arr_at_risk": round(arr * churn_probability, 2),
            "estimated_cost": round(min(25.0, arr * 0.01), 2),
            "expected_arr_saved": round(arr * churn_probability * 0.15, 2),
            "net_value": round(arr * churn_probability * 0.15 - min(25.0, arr * 0.01), 2),
            "expected_roi_pct": 0.0,
        }
        channel = "Automated Email"
    else:
        primary_title = primary.title
        urgency = primary.urgency if churn_probability >= 0.60 else "7d"
        econ = estimate_action_economics(arr, churn_probability, primary)
        channel = primary.channel

    company = str(row.get("company_name") or row.get("customer_id") or "Valued Customer")
    service = str(row.get("service_type", "subscription"))
    draft = (
        f"Hi {company} team,\n\n"
        f"We noticed your recent {service} activity and wanted to proactively check in to ensure "
        f"you're getting maximum value from your {row.get('plan_tier', 'current')} plan. "
        f"As a thank-you for your partnership, we'd love to offer: {primary.action_steps[0]} "
        f"Would a quick 15-minute review this week work for you?\n\n"
        f"Best regards,\nRetainIQ Customer Success Team"
    )

    return {
        "primary_key": primary.key,
        "recommended_action": primary_title,
        "secondary_action": secondary.title,
        "channel": channel,
        "urgency": urgency,
        "trigger_summary": primary.trigger_summary,
        "action_steps": list(primary.action_steps),
        "industry_examples": primary.industry_examples,
        "expected_lift_pct": primary.expected_lift_pct,
        "draft_message": draft,
        **econ,
    }


def simulate_portfolio_roi(
    arr_at_risk_total: float,
    targeted_count: int,
    avg_cost_per_account: float,
    save_rate_pct: float = DEFAULT_SAVE_RATE * 100.0,
) -> dict[str, float]:
    """Simulate total retention campaign spend, ARR preserved, net impact, and ROI."""
    total_cost = max(0.0, targeted_count * avg_cost_per_account)
    arr_saved = max(0.0, arr_at_risk_total * (save_rate_pct / 100.0))
    net_gain = arr_saved - total_cost
    roi_pct = (net_gain / total_cost * 100.0) if total_cost > 0 else 0.0
    return {
        "targeted_count": float(targeted_count),
        "total_cost": round(total_cost, 2),
        "arr_saved": round(arr_saved, 2),
        "net_gain": round(net_gain, 2),
        "roi_pct": round(roi_pct, 1),
    }
