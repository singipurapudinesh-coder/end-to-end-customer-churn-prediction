"""SQLite database initialization, CRUD operations, and safe read-only SQL studio."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import ANALYTICS_SQL_PATH, DB_PATH, SCHEMA_SQL_PATH, ensure_dirs

_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|VACUUM|REINDEX|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def _connect(db_path: Path = DB_PATH, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    else:
        ensure_dirs()
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database(db_path: Path = DB_PATH) -> None:
    """Create tables, indexes, and analytical views from schema.sql."""
    schema_sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    with _connect(db_path) as conn:
        conn.executescript(schema_sql)
        conn.commit()


def load_core_tables(
    customers_df: pd.DataFrame,
    billing_df: pd.DataFrame,
    tickets_df: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> None:
    """Replace core analytical tables while preserving operational tables if empty/fresh."""
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("DELETE FROM support_tickets;")
        conn.execute("DELETE FROM monthly_billing_history;")
        conn.execute("DELETE FROM customers;")
        conn.execute("PRAGMA foreign_keys = ON;")

        customers_df.to_sql("customers", conn, if_exists="append", index=False)
        billing_df.to_sql("monthly_billing_history", conn, if_exists="append", index=False)
        tickets_df.to_sql("support_tickets", conn, if_exists="append", index=False)
        conn.commit()


def log_predictions(
    scored_df: pd.DataFrame,
    model_version: str,
    source: str = "batch_scoring",
    replace_source: bool = False,
    db_path: Path = DB_PATH,
) -> int:
    """Persist churn predictions into predictions_log with parameterized safety."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    valid_ids: set[str] = set()
    with _connect(db_path) as conn:
        if replace_source:
            conn.execute("DELETE FROM predictions_log WHERE source = ?", (source,))
        cur = conn.execute("SELECT customer_id FROM customers;")
        valid_ids = {r[0] for r in cur.fetchall()}

        rows = []
        for rec in scored_df.to_dict(orient="records"):
            cid = rec.get("customer_id")
            if cid not in valid_ids:
                cid = None
            rows.append(
                (
                    cid,
                    now_iso,
                    model_version,
                    source,
                    float(rec["churn_probability"]),
                    str(rec["risk_tier"]),
                    float(rec["annual_revenue_at_risk"]),
                    str(rec.get("top_driver", ""))[:200],
                    str(rec.get("recommended_action", ""))[:200],
                )
            )
        conn.executemany(
            """
            INSERT INTO predictions_log (
                customer_id, scored_at, model_version, source,
                churn_probability, risk_tier, annual_revenue_at_risk,
                top_driver, recommended_action
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def log_monitoring_run(metrics_dict: dict, db_path: Path = DB_PATH) -> None:
    """Insert a model performance/drift monitoring record into model_monitoring_runs."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_monitoring_runs (
                run_timestamp, model_name, model_version, dataset_split,
                sample_size, roc_auc, pr_auc, f1_score, precision_score,
                recall_score, brier_score, mean_psi, drift_status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                metrics_dict["model_name"],
                metrics_dict["model_version"],
                metrics_dict["dataset_split"],
                int(metrics_dict["sample_size"]),
                float(metrics_dict["roc_auc"]) if metrics_dict.get("roc_auc") is not None else None,
                float(metrics_dict["pr_auc"]) if metrics_dict.get("pr_auc") is not None else None,
                float(metrics_dict["f1_score"]) if metrics_dict.get("f1_score") is not None else None,
                float(metrics_dict["precision_score"]) if metrics_dict.get("precision_score") is not None else None,
                float(metrics_dict["recall_score"]) if metrics_dict.get("recall_score") is not None else None,
                float(metrics_dict["brier_score"]) if metrics_dict.get("brier_score") is not None else None,
                float(metrics_dict["mean_psi"]) if metrics_dict.get("mean_psi") is not None else None,
                str(metrics_dict["drift_status"]),
                str(metrics_dict.get("notes", "")),
            ),
        )
        conn.commit()


def create_retention_campaign(
    campaign_name: str,
    segment_filter: str,
    risk_tier: str,
    playbook_title: str,
    channel: str,
    members_df: pd.DataFrame,
    estimated_cost: float,
    expected_arr_saved: float,
    status: str = "Active",
    db_path: Path = DB_PATH,
) -> int:
    """Create a retention campaign and insert its target members into SQLite."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    total_arr = float(members_df["annual_revenue_at_risk"].sum())
    roi_pct = ((expected_arr_saved - estimated_cost) / estimated_cost * 100.0) if estimated_cost > 0 else 0.0

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO retention_campaigns (
                campaign_name, segment_filter, risk_tier, playbook_title,
                channel, target_count, total_arr_at_risk, estimated_cost,
                expected_arr_saved, expected_roi_pct, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                campaign_name,
                segment_filter,
                risk_tier,
                playbook_title,
                channel,
                int(len(members_df)),
                round(total_arr, 2),
                round(float(estimated_cost), 2),
                round(float(expected_arr_saved), 2),
                round(float(roi_pct), 1),
                status,
                now_iso,
            ),
        )
        campaign_id = int(cur.lastrowid)

        valid_ids = {r[0] for r in conn.execute("SELECT customer_id FROM customers;").fetchall()}
        member_rows = []
        for rec in members_df.to_dict(orient="records"):
            cid = rec.get("customer_id")
            if cid in valid_ids:
                member_rows.append(
                    (
                        campaign_id,
                        cid,
                        float(rec["churn_probability"]),
                        float(rec["annual_revenue_at_risk"]),
                        str(rec.get("recommended_action", playbook_title)),
                        "Queued",
                    )
                )
        conn.executemany(
            """
            INSERT INTO campaign_members (
                campaign_id, customer_id, churn_probability,
                arr_at_risk, recommended_action, outreach_status
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            member_rows,
        )
        conn.commit()
    return campaign_id


def update_campaign_status(campaign_id: int, new_status: str, db_path: Path = DB_PATH) -> None:
    if new_status not in ("Draft", "Active", "Completed", "Paused"):
        raise ValueError(f"Invalid status: {new_status}")
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE retention_campaigns SET status = ? WHERE campaign_id = ?",
            (new_status, int(campaign_id)),
        )
        conn.commit()


def seed_initial_campaigns_if_empty(scored_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Seed two realistic starter retention campaigns if none exist yet."""
    with _connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM retention_campaigns;").fetchone()[0]
    if count > 0:
        return

    ent_high = (
        scored_df[(scored_df["segment"] == "Enterprise") & (scored_df["risk_tier"] == "High")]
        .sort_values("annual_revenue_at_risk", ascending=False)
        .head(18)
    )
    if not ent_high.empty:
        est_cost = float(len(ent_high) * 1850.0)
        est_saved = float(ent_high["annual_revenue_at_risk"].sum() * 0.38)
        create_retention_campaign(
            campaign_name="Q4 Enterprise Executive QBR Rescue",
            segment_filter="Enterprise",
            risk_tier="High",
            playbook_title="Executive QBR & Value Realization",
            channel="CSM Call + Exec Sponsor",
            members_df=ent_high,
            estimated_cost=est_cost,
            expected_arr_saved=est_saved,
            status="Active",
            db_path=db_path,
        )

    mm_high = (
        scored_df[(scored_df["segment"] == "Mid-Market") & (scored_df["risk_tier"] == "High")]
        .sort_values("annual_revenue_at_risk", ascending=False)
        .head(35)
    )
    if not mm_high.empty:
        est_cost = float(len(mm_high) * 420.0)
        est_saved = float(mm_high["annual_revenue_at_risk"].sum() * 0.32)
        create_retention_campaign(
            campaign_name="Mid-Market Annual Lock-In Incentive",
            segment_filter="Mid-Market",
            risk_tier="High",
            playbook_title="Annual Contract Migration Offer",
            channel="Email + CSM Follow-up",
            members_df=mm_high,
            estimated_cost=est_cost,
            expected_arr_saved=est_saved,
            status="Draft",
            db_path=db_path,
        )


def is_safe_readonly_sql(query: str) -> tuple[bool, str]:
    """Validate SQL Studio queries so only single read-only SELECT/WITH/PRAGMA run."""
    cleaned = re.sub(r"--.*?$", "", query, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL).strip()
    if not cleaned:
        return False, "Query is empty."
    # Strip trailing single semicolon, reject any interior semicolon
    stripped = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in stripped:
        return False, "Only a single SQL statement is allowed."
    first_token = stripped.split(None, 1)[0].upper()
    if first_token not in ("SELECT", "WITH", "PRAGMA", "EXPLAIN"):
        return False, f"Only read-only queries (SELECT, WITH, PRAGMA, EXPLAIN) are allowed; got '{first_token}'."
    if _FORBIDDEN_SQL_KEYWORDS.search(stripped):
        return False, "Query contains disallowed write or DDL keyword."
    return True, "OK"


def run_readonly_query(query: str, params: tuple | None = None, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Execute a validated read-only SQL query and return a DataFrame."""
    ok, msg = is_safe_readonly_sql(query)
    if not ok:
        raise ValueError(msg)
    with _connect(db_path, readonly=True) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_table_inventory(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return table and view names with row counts from SQLite."""
    meta = run_readonly_query(
        """
        SELECT name, type
        FROM sqlite_master
        WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'
        ORDER BY type, name;
        """,
        db_path=db_path,
    )
    counts = []
    for name in meta["name"].tolist():
        # Safe identifier quoting since name comes from sqlite_master
        quoted = '"' + name.replace('"', '""') + '"'
        c_df = run_readonly_query(f"SELECT COUNT(*) AS cnt FROM {quoted};", db_path=db_path)
        counts.append(int(c_df["cnt"].iloc[0]))
    meta["row_count"] = counts
    return meta


def load_saved_sql_queries() -> dict[str, str]:
    """Parse named portfolio queries from sql/analytics_queries.sql."""
    text = ANALYTICS_SQL_PATH.read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*\[(Q\d+)\]\s*(.+?)$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    queries: dict[str, str] = {}
    for i, m in enumerate(matches):
        label = f"{m.group(1)}: {m.group(2).strip()}"
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sql_body = text[start:end].strip()
        if sql_body:
            queries[label] = sql_body
    return queries
