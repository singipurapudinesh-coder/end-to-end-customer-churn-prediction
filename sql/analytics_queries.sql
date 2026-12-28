-- Portfolio-Grade Analytical SQL Queries for RetainIQ Churn System

-- [Q1] High-Risk Revenue Concentration by Segment & Service Vertical
SELECT
    segment,
    service_type,
    COUNT(*) AS accounts,
    ROUND(AVG(churn_probability) * 100.0, 1) AS avg_churn_prob_pct,
    SUM(CASE WHEN risk_tier = 'High' THEN 1 ELSE 0 END) AS high_risk_accounts,
    ROUND(SUM(annual_revenue_at_risk), 0) AS expected_arr_at_risk,
    ROUND(
        100.0 * SUM(annual_revenue_at_risk) /
        NULLIF(SUM(SUM(annual_revenue_at_risk)) OVER (), 0),
        1
    ) AS pct_of_total_risk
FROM v_latest_customer_risk
WHERE churn_probability IS NOT NULL
GROUP BY segment, service_type
ORDER BY expected_arr_at_risk DESC
LIMIT 15;

-- [Q2] Monthly Churn Trend with MoM Delta & 3-Month Rolling Average (Window Functions)
WITH monthly AS (
    SELECT
        reference_month,
        accounts_observed,
        churned_accounts,
        actual_churn_rate_pct,
        churned_arr
    FROM v_monthly_churn_trend
)
SELECT
    reference_month,
    accounts_observed,
    churned_accounts,
    actual_churn_rate_pct,
    ROUND(
        actual_churn_rate_pct - LAG(actual_churn_rate_pct) OVER (ORDER BY reference_month),
        2
    ) AS mom_change_pp,
    ROUND(
        AVG(actual_churn_rate_pct) OVER (
            ORDER BY reference_month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_3m_churn_pct,
    ROUND(churned_arr, 0) AS churned_arr
FROM monthly
ORDER BY reference_month;

-- [Q3] Top 20 Priority Accounts to Save (Probability x ARR Ranking)
SELECT
    customer_id,
    company_name,
    segment,
    service_type,
    contract_type,
    ROUND(annual_revenue, 0) AS arr_usd,
    ROUND(churn_probability * 100.0, 1) AS churn_prob_pct,
    ROUND(annual_revenue_at_risk, 0) AS arr_at_risk_usd,
    risk_tier,
    top_driver,
    recommended_action,
    RANK() OVER (ORDER BY annual_revenue_at_risk DESC) AS priority_rank
FROM v_latest_customer_risk
WHERE risk_tier = 'High'
ORDER BY annual_revenue_at_risk DESC
LIMIT 20;

-- [Q4] Contract Type & Auto-Pay Retention Lift Analysis
SELECT
    contract_type,
    CASE WHEN autopay_enabled = 1 THEN 'Auto-Pay ON' ELSE 'Manual Payment' END AS payment_mode,
    COUNT(*) AS accounts,
    ROUND(AVG(tenure_months), 1) AS avg_tenure_months,
    ROUND(AVG(payment_failures_90d), 2) AS avg_payment_failures,
    ROUND(AVG(churned) * 100.0, 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churned = 1 THEN annual_revenue ELSE 0 END), 0) AS lost_arr
FROM customers
GROUP BY contract_type, autopay_enabled
ORDER BY churn_rate_pct DESC;

-- [Q5] Support Ticket Escalation Impact on Customer Churn (Multi-Table Join)
WITH ticket_summary AS (
    SELECT
        customer_id,
        COUNT(*) AS logged_tickets,
        SUM(CASE WHEN severity IN ('High', 'Critical') THEN 1 ELSE 0 END) AS severe_tickets,
        ROUND(AVG(resolution_hours), 1) AS avg_res_hrs,
        ROUND(AVG(csat_score), 2) AS avg_csat
    FROM support_tickets
    GROUP BY customer_id
)
SELECT
    CASE
        WHEN COALESCE(t.severe_tickets, 0) = 0 THEN '0 Severe Tickets'
        WHEN t.severe_tickets = 1 THEN '1 Severe Ticket'
        WHEN t.severe_tickets = 2 THEN '2 Severe Tickets'
        ELSE '3+ Severe Tickets'
    END AS severity_bucket,
    COUNT(*) AS accounts,
    ROUND(AVG(COALESCE(t.avg_res_hrs, 0)), 1) AS avg_resolution_hrs,
    ROUND(AVG(t.avg_csat), 2) AS avg_ticket_csat,
    ROUND(AVG(c.churned) * 100.0, 2) AS churn_rate_pct
FROM customers c
LEFT JOIN ticket_summary t ON c.customer_id = t.customer_id
GROUP BY severity_bucket
ORDER BY churn_rate_pct ASC;

-- [Q6] Pareto Revenue-at-Risk Deciles (NTILE Window Function)
WITH scored AS (
    SELECT
        customer_id,
        annual_revenue_at_risk,
        churn_probability,
        NTILE(10) OVER (ORDER BY annual_revenue_at_risk DESC) AS risk_decile
    FROM v_latest_customer_risk
    WHERE churn_probability IS NOT NULL
)
SELECT
    risk_decile,
    COUNT(*) AS accounts,
    ROUND(MIN(churn_probability) * 100.0, 1) AS min_prob_pct,
    ROUND(AVG(churn_probability) * 100.0, 1) AS avg_prob_pct,
    ROUND(SUM(annual_revenue_at_risk), 0) AS decile_arr_at_risk,
    ROUND(
        100.0 * SUM(annual_revenue_at_risk) /
        NULLIF(SUM(SUM(annual_revenue_at_risk)) OVER (), 0),
        1
    ) AS share_of_risk_pct
FROM scored
GROUP BY risk_decile
ORDER BY risk_decile;

-- [Q7] Retention Campaign Performance Summary
SELECT
    campaign_id,
    campaign_name,
    playbook_title,
    channel,
    target_count,
    ROUND(total_arr_at_risk, 0) AS arr_at_risk,
    ROUND(estimated_cost, 0) AS estimated_cost,
    ROUND(expected_arr_saved, 0) AS expected_arr_saved,
    ROUND(expected_roi_pct, 1) AS roi_pct,
    status,
    created_at
FROM retention_campaigns
ORDER BY created_at DESC;
