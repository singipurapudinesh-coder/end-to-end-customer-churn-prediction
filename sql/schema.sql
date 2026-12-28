-- Normalized SQLite Schema for RetainIQ Customer Churn Prediction System
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    customer_id             TEXT PRIMARY KEY,
    company_name            TEXT NOT NULL,
    segment                 TEXT NOT NULL CHECK (segment IN ('Enterprise', 'Mid-Market', 'SMB')),
    service_type            TEXT NOT NULL,
    plan_tier               TEXT NOT NULL CHECK (plan_tier IN ('Basic', 'Standard', 'Premium', 'Ultra')),
    region                  TEXT NOT NULL,
    contract_type           TEXT NOT NULL CHECK (contract_type IN ('Month-to-month', 'One year', 'Two year')),
    payment_method          TEXT NOT NULL,
    autopay_enabled         INTEGER NOT NULL CHECK (autopay_enabled IN (0, 1)),
    signup_month            TEXT NOT NULL,
    reference_month         TEXT NOT NULL,
    tenure_months           INTEGER NOT NULL CHECK (tenure_months >= 0),
    monthly_charges         REAL NOT NULL CHECK (monthly_charges > 0),
    annual_revenue          REAL NOT NULL CHECK (annual_revenue > 0),
    total_charges           REAL,
    health_score            REAL NOT NULL CHECK (health_score BETWEEN 0 AND 100),
    nps_score               REAL,
    seat_utilization_pct    REAL NOT NULL CHECK (seat_utilization_pct BETWEEN 0 AND 100),
    avg_monthly_usage_index REAL,
    usage_trend_3m_pct      REAL NOT NULL,
    days_since_last_login   INTEGER NOT NULL CHECK (days_since_last_login >= 0),
    support_tickets_90d     INTEGER NOT NULL CHECK (support_tickets_90d >= 0),
    avg_resolution_hours    REAL NOT NULL CHECK (avg_resolution_hours >= 0),
    payment_failures_90d    INTEGER NOT NULL CHECK (payment_failures_90d >= 0),
    days_to_renewal         INTEGER NOT NULL CHECK (days_to_renewal >= 0),
    tech_support_addon      INTEGER NOT NULL CHECK (tech_support_addon IN (0, 1)),
    security_backup_addon   INTEGER NOT NULL CHECK (security_backup_addon IN (0, 1)),
    multi_product_count     INTEGER NOT NULL CHECK (multi_product_count >= 1),
    price_increase_last_6m  INTEGER NOT NULL CHECK (price_increase_last_6m IN (0, 1)),
    churned                 INTEGER NOT NULL CHECK (churned IN (0, 1))
);

CREATE TABLE IF NOT EXISTS monthly_billing_history (
    history_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id             TEXT NOT NULL,
    billing_month           TEXT NOT NULL,
    monthly_bill            REAL NOT NULL,
    usage_index             REAL NOT NULL,
    health_score            REAL NOT NULL,
    active_days             INTEGER NOT NULL,
    payment_status          TEXT NOT NULL CHECK (payment_status IN ('Paid', 'Delayed', 'Failed')),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE,
    UNIQUE (customer_id, billing_month)
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id               TEXT PRIMARY KEY,
    customer_id             TEXT NOT NULL,
    created_month           TEXT NOT NULL,
    category                TEXT NOT NULL,
    severity                TEXT NOT NULL CHECK (severity IN ('Low', 'Medium', 'High', 'Critical')),
    resolution_hours        REAL NOT NULL,
    resolved_first_contact  INTEGER NOT NULL CHECK (resolved_first_contact IN (0, 1)),
    csat_score              INTEGER CHECK (csat_score BETWEEN 1 AND 5),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions_log (
    prediction_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id             TEXT,
    scored_at               TEXT NOT NULL,
    model_version           TEXT NOT NULL,
    source                  TEXT NOT NULL,
    churn_probability       REAL NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    risk_tier               TEXT NOT NULL CHECK (risk_tier IN ('Low', 'Medium', 'High')),
    annual_revenue_at_risk  REAL NOT NULL,
    top_driver              TEXT,
    recommended_action      TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS retention_campaigns (
    campaign_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_name           TEXT NOT NULL,
    segment_filter          TEXT,
    risk_tier               TEXT,
    playbook_title          TEXT NOT NULL,
    channel                 TEXT NOT NULL,
    target_count            INTEGER NOT NULL,
    total_arr_at_risk       REAL NOT NULL,
    estimated_cost          REAL NOT NULL,
    expected_arr_saved      REAL NOT NULL,
    expected_roi_pct        REAL NOT NULL,
    status                  TEXT NOT NULL CHECK (status IN ('Draft', 'Active', 'Completed', 'Paused')),
    created_at              TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campaign_members (
    member_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id             INTEGER NOT NULL,
    customer_id             TEXT NOT NULL,
    churn_probability       REAL NOT NULL,
    arr_at_risk             REAL NOT NULL,
    recommended_action      TEXT NOT NULL,
    outreach_status         TEXT NOT NULL DEFAULT 'Queued',
    FOREIGN KEY (campaign_id) REFERENCES retention_campaigns(campaign_id) ON DELETE CASCADE,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_monitoring_runs (
    run_id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_timestamp           TEXT NOT NULL,
    model_name              TEXT NOT NULL,
    model_version           TEXT NOT NULL,
    dataset_split           TEXT NOT NULL,
    sample_size             INTEGER NOT NULL,
    roc_auc                 REAL,
    pr_auc                  REAL,
    f1_score                REAL,
    precision_score         REAL,
    recall_score            REAL,
    brier_score             REAL,
    mean_psi                REAL,
    drift_status            TEXT NOT NULL CHECK (drift_status IN ('Healthy', 'Warning', 'Alert')),
    notes                   TEXT
);

-- Indexes for fast dashboard queries
CREATE INDEX IF NOT EXISTS idx_customers_segment ON customers(segment);
CREATE INDEX IF NOT EXISTS idx_customers_ref_month ON customers(reference_month);
CREATE INDEX IF NOT EXISTS idx_customers_service ON customers(service_type);
CREATE INDEX IF NOT EXISTS idx_customers_contract ON customers(contract_type);
CREATE INDEX IF NOT EXISTS idx_billing_customer ON monthly_billing_history(customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_customer ON support_tickets(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_customer ON predictions_log(customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_scored_at ON predictions_log(scored_at);

-- Analytical Views
DROP VIEW IF EXISTS v_latest_customer_risk;
CREATE VIEW v_latest_customer_risk AS
SELECT
    c.customer_id,
    c.company_name,
    c.segment,
    c.service_type,
    c.plan_tier,
    c.contract_type,
    c.reference_month,
    c.tenure_months,
    c.monthly_charges,
    c.annual_revenue,
    c.health_score,
    c.nps_score,
    c.support_tickets_90d,
    c.payment_failures_90d,
    c.churned,
    p.churn_probability,
    p.risk_tier,
    p.annual_revenue_at_risk,
    p.top_driver,
    p.recommended_action,
    p.model_version,
    p.scored_at
FROM customers c
LEFT JOIN predictions_log p
    ON p.prediction_id = (
        SELECT MAX(p2.prediction_id)
        FROM predictions_log p2
        WHERE p2.customer_id = c.customer_id
    );

DROP VIEW IF EXISTS v_segment_arr_summary;
CREATE VIEW v_segment_arr_summary AS
SELECT
    segment,
    COUNT(*) AS total_accounts,
    ROUND(SUM(annual_revenue), 2) AS total_arr,
    ROUND(AVG(health_score), 1) AS avg_health_score,
    ROUND(AVG(nps_score), 2) AS avg_nps_score,
    ROUND(SUM(churned) * 100.0 / COUNT(*), 2) AS actual_churn_rate_pct,
    ROUND(SUM(CASE WHEN churned = 1 THEN annual_revenue ELSE 0 END), 2) AS churned_arr
FROM customers
GROUP BY segment;

DROP VIEW IF EXISTS v_monthly_churn_trend;
CREATE VIEW v_monthly_churn_trend AS
SELECT
    reference_month,
    COUNT(*) AS accounts_observed,
    SUM(churned) AS churned_accounts,
    ROUND(AVG(churned) * 100.0, 2) AS actual_churn_rate_pct,
    ROUND(AVG(health_score), 1) AS avg_health_score,
    ROUND(AVG(support_tickets_90d), 2) AS avg_tickets_90d,
    ROUND(SUM(annual_revenue), 2) AS monitored_arr,
    ROUND(SUM(CASE WHEN churned = 1 THEN annual_revenue ELSE 0 END), 2) AS churned_arr
FROM customers
GROUP BY reference_month
ORDER BY reference_month;
