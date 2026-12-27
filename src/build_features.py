import os
from pathlib import Path
import pandas as pd
import psycopg
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
SCHEMA_PATH = Path(__file__).parent / "schema.sql"
FEATURES_CSV = Path("data/features.csv")

CUTOFF_DATES = [
    "2025-01-01T00:00:00Z",
    "2025-07-01T00:00:00Z",
    "2026-07-01T00:00:00Z",
]

WEEKLY_SQL = """
TRUNCATE TABLE weekly_metrics;

WITH weeks AS (
    SELECT generate_series(
        DATE '2024-06-03',
        DATE '2026-12-21',
        INTERVAL '7 days'
    )::date AS week_start
),
repo_weeks AS (
    SELECT r.id AS repo_id, w.week_start
    FROM repos r
    CROSS JOIN weeks w
),
commit_agg AS (
    SELECT
        repo_id,
        DATE_TRUNC('week', committed_at AT TIME ZONE 'UTC')::date AS week_start,
        COUNT(*) AS commits_count,
        COUNT(DISTINCT COALESCE(NULLIF(author_login, ''), author_email)) AS active_contributors
    FROM commits
    GROUP BY repo_id, week_start
),
issues_opened_agg AS (
    SELECT
        repo_id,
        DATE_TRUNC('week', created_at AT TIME ZONE 'UTC')::date AS week_start,
        COUNT(*) FILTER (WHERE is_pr = false) AS issues_opened,
        COUNT(*) FILTER (WHERE is_pr = true) AS prs_opened
    FROM issues
    GROUP BY repo_id, week_start
),
issues_closed_agg AS (
    SELECT
        repo_id,
        DATE_TRUNC('week', closed_at AT TIME ZONE 'UTC')::date AS week_start,
        COUNT(*) FILTER (WHERE is_pr = false) AS issues_closed,
        COUNT(*) FILTER (WHERE is_pr = true) AS prs_closed
    FROM issues
    WHERE closed_at IS NOT NULL
    GROUP BY repo_id, week_start
),
backlog_agg AS (
    SELECT
        rw.repo_id,
        rw.week_start,
        COUNT(i.issue_number) AS open_backlog_end
    FROM repo_weeks rw
    LEFT JOIN issues i
        ON i.repo_id = rw.repo_id
        AND i.is_pr = false
        AND i.created_at < ((rw.week_start + 7)::timestamp AT TIME ZONE 'UTC')
        AND (i.closed_at IS NULL OR i.closed_at >= ((rw.week_start + 7)::timestamp AT TIME ZONE 'UTC'))
    GROUP BY rw.repo_id, rw.week_start
)
INSERT INTO weekly_metrics (
    repo_id, week_start, commits_count, active_contributors,
    issues_opened, issues_closed, prs_opened, prs_closed, open_backlog_end
)
SELECT
    rw.repo_id,
    rw.week_start,
    COALESCE(c.commits_count, 0),
    COALESCE(c.active_contributors, 0),
    COALESCE(io.issues_opened, 0),
    COALESCE(ic.issues_closed, 0),
    COALESCE(io.prs_opened, 0),
    COALESCE(ic.prs_closed, 0),
    COALESCE(b.open_backlog_end, 0)
FROM repo_weeks rw
LEFT JOIN commit_agg c ON c.repo_id = rw.repo_id AND c.week_start = rw.week_start
LEFT JOIN issues_opened_agg io ON io.repo_id = rw.repo_id AND io.week_start = rw.week_start
LEFT JOIN issues_closed_agg ic ON ic.repo_id = rw.repo_id AND ic.week_start = rw.week_start
LEFT JOIN backlog_agg b ON b.repo_id = rw.repo_id AND b.week_start = rw.week_start;
"""

CUTOFF_SQL = """
INSERT INTO cutoff_features (
    repo_id, full_name, cutoff_date,
    commits_30d, commits_90d, commits_180d,
    contributors_30d, contributors_90d, contributors_180d,
    days_since_last_commit,
    open_issues_at_cutoff, open_prs_at_cutoff,
    issues_opened_90d, issues_closed_90d,
    issue_close_ratio_90d, commit_trend_ratio,
    went_quiet
)
WITH params AS (
    SELECT %s::timestamptz AS t
),
commit_stats AS (
    SELECT
        r.id AS repo_id,
        r.full_name,
        p.t,
        COUNT(*) FILTER (WHERE c.committed_at > p.t - INTERVAL '30 days' AND c.committed_at <= p.t) AS commits_30d,
        COUNT(*) FILTER (WHERE c.committed_at > p.t - INTERVAL '90 days' AND c.committed_at <= p.t) AS commits_90d,
        COUNT(*) FILTER (WHERE c.committed_at > p.t - INTERVAL '180 days' AND c.committed_at <= p.t) AS commits_180d,
        COUNT(DISTINCT COALESCE(NULLIF(c.author_login, ''), c.author_email))
            FILTER (WHERE c.committed_at > p.t - INTERVAL '30 days' AND c.committed_at <= p.t) AS contributors_30d,
        COUNT(DISTINCT COALESCE(NULLIF(c.author_login, ''), c.author_email))
            FILTER (WHERE c.committed_at > p.t - INTERVAL '90 days' AND c.committed_at <= p.t) AS contributors_90d,
        COUNT(DISTINCT COALESCE(NULLIF(c.author_login, ''), c.author_email))
            FILTER (WHERE c.committed_at > p.t - INTERVAL '180 days' AND c.committed_at <= p.t) AS contributors_180d,
        MAX(c.committed_at) FILTER (WHERE c.committed_at <= p.t) AS last_commit_at,
        COUNT(*) FILTER (WHERE c.committed_at > p.t AND c.committed_at <= p.t + INTERVAL '90 days') AS future_commits_90d
    FROM repos r
    CROSS JOIN params p
    LEFT JOIN commits c ON c.repo_id = r.id
    GROUP BY r.id, r.full_name, p.t
),
issue_stats AS (
    SELECT
        r.id AS repo_id,
        COUNT(*) FILTER (
            WHERE i.is_pr = false
              AND i.created_at <= p.t
              AND (i.closed_at IS NULL OR i.closed_at > p.t)
        ) AS open_issues_at_cutoff,
        COUNT(*) FILTER (
            WHERE i.is_pr = true
              AND i.created_at <= p.t
              AND (i.closed_at IS NULL OR i.closed_at > p.t)
        ) AS open_prs_at_cutoff,
        COUNT(*) FILTER (
            WHERE i.is_pr = false
              AND i.created_at > p.t - INTERVAL '90 days'
              AND i.created_at <= p.t
        ) AS issues_opened_90d,
        COUNT(*) FILTER (
            WHERE i.is_pr = false
              AND i.closed_at > p.t - INTERVAL '90 days'
              AND i.closed_at <= p.t
        ) AS issues_closed_90d
    FROM repos r
    CROSS JOIN params p
    LEFT JOIN issues i ON i.repo_id = r.id
    GROUP BY r.id, p.t
)
SELECT
    cs.repo_id,
    cs.full_name,
    cs.t::date AS cutoff_date,
    cs.commits_30d,
    cs.commits_90d,
    cs.commits_180d,
    cs.contributors_30d,
    cs.contributors_90d,
    cs.contributors_180d,
    EXTRACT(EPOCH FROM (cs.t - cs.last_commit_at)) / 86400.0 AS days_since_last_commit,
    COALESCE(ist.open_issues_at_cutoff, 0),
    COALESCE(ist.open_prs_at_cutoff, 0),
    COALESCE(ist.issues_opened_90d, 0),
    COALESCE(ist.issues_closed_90d, 0),
    -- Smoothed ratio avoids division by zero (0.0 when no inflow or outflow)
    CASE
        WHEN (COALESCE(ist.issues_opened_90d, 0) + COALESCE(ist.issues_closed_90d, 0)) = 0 THEN 0.0
        ELSE ist.issues_closed_90d::float / (ist.issues_opened_90d + ist.issues_closed_90d)
    END AS issue_close_ratio_90d,
    cs.commits_30d::float / (cs.commits_90d / 3.0) AS commit_trend_ratio,
    CASE WHEN cs.future_commits_90d = 0 THEN 1 ELSE 0 END AS went_quiet
FROM commit_stats cs
LEFT JOIN issue_stats ist ON ist.repo_id = cs.repo_id
WHERE cs.commits_90d >= 1;  -- Eligibility rule: active in (T - 90d, T]
"""


def run_sanity_checks(conn: psycopg.Connection, df: pd.DataFrame) -> None:
    print("\n=== SANITY CHECKS ===")

    # 1. weekly_metrics uniformity
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM weekly_metrics;")
        total_wm = cur.fetchone()[0]
        cur.execute("""
            SELECT MIN(cnt), MAX(cnt), COUNT(*)
            FROM (SELECT repo_id, COUNT(*) AS cnt FROM weekly_metrics GROUP BY repo_id) s;
        """)
        min_w, max_w, n_repos = cur.fetchone()
    print(f"weekly_metrics: {total_wm} total rows across {n_repos} repos (weeks per repo: min={min_w}, max={max_w})")

    # 2 & 3. cutoff_features counts & label balance
    print("\ncutoff_features rows & class balance by cutoff_date:")
    summary = df.groupby("cutoff_date")["went_quiet"].value_counts().unstack(fill_value=0)
    summary["total"] = summary.sum(axis=1)
    print(summary.to_string())

    # 4. days_since_last_commit bounds
    d_min = df["days_since_last_commit"].min()
    d_max = df["days_since_last_commit"].max()
    print(f"\ndays_since_last_commit: min={d_min:.2f}, max={d_max:.2f} (expected: 0 to 90)")

    # 5. NaN / inf check
    num_cols = df.select_dtypes(include="number")
    nan_count = int(num_cols.isna().sum().sum())
    inf_count = int((num_cols.abs() == float("inf")).sum().sum())
    print(f"NaN count: {nan_count} | Inf count: {inf_count}")


def main() -> None:
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(DATABASE_URL) as conn:
        # Ensure new tables exist
        with conn.cursor() as cur:
            cur.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.commit()

        # Build weekly_metrics
        print("Building weekly_metrics...")
        with conn.cursor() as cur:
            cur.execute(WEEKLY_SQL)
        conn.commit()

        # Build cutoff_features
        print("Building cutoff_features...")
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE cutoff_features;")
            for cutoff in CUTOFF_DATES:
                cur.execute(CUTOFF_SQL, (cutoff,))
        conn.commit()

        # Export to CSV for fast Day 1 pandas/XGBoost work
        df = pd.read_sql("SELECT * FROM cutoff_features ORDER BY cutoff_date, repo_id;", conn)
        df.to_csv(FEATURES_CSV, index=False)
        print(f"Saved {len(df)} rows to {FEATURES_CSV}")

        run_sanity_checks(conn, df)


if __name__ == "__main__":
    main()