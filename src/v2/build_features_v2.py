"""Build leak-free v2 cutoff features (bot-aware, bus factor, PR merges, response time, releases)
and contiguous weekly_metrics_v2 for time-series forecasting.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = Path("data/v2/pulsecheck_v2.db")
FEATURES_PARQUET = Path("data/v2/features_v2.parquet")
FEATURES_CSV = Path("data/v2/features_v2.csv")
WEEKLY_PARQUET = Path("data/v2/weekly_metrics_v2.parquet")

# Quarterly cutoffs (2025-Q1 .. 2026-Q2 train, 2026-07-01 holdout matching v1!)
CUTOFF_DATES = [
    "2025-01-01T00:00:00Z",
    "2025-04-01T00:00:00Z",
    "2025-07-01T00:00:00Z",
    "2025-10-01T00:00:00Z",
    "2026-01-01T00:00:00Z",
    "2026-04-01T00:00:00Z",
    "2026-07-01T00:00:00Z",
]

FEATURE_COLS_V2 = [
    "commits_30d",
    "commits_90d",
    "commits_180d",
    "human_commits_30d",
    "human_commits_90d",
    "human_commits_180d",
    "bot_commit_share_90d",
    "contributors_90d",
    "human_contributors_90d",
    "human_contributors_180d",
    "bus_factor_top1_90d",
    "days_since_last_commit",
    "days_since_last_human_commit",
    "commit_trend_ratio",
    "human_recent_share_90d",
    "prs_opened_90d",
    "prs_merged_90d",
    "pr_merge_rate_90d",
    "issues_opened_90d",
    "issues_closed_90d",
    "issue_close_ratio_90d",
    "releases_180d",
    "has_response_data_90d",
    "median_first_response_h_90d",
]


def _to_dt_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def build_features(conn: sqlite3.Connection) -> pd.DataFrame:
    repos = pd.read_sql_query("SELECT * FROM repos_v2;", conn)
    commits = pd.read_sql_query("SELECT repo_id, author_key, is_bot, committed_at FROM commits_v2;", conn)
    issues = pd.read_sql_query("SELECT repo_id, is_bot, created_at, closed_at, first_response_at FROM issues_v2;", conn)
    prs = pd.read_sql_query("SELECT repo_id, is_bot, created_at, merged_at, closed_at FROM prs_v2;", conn)
    releases = pd.read_sql_query("SELECT repo_id, published_at FROM releases_v2;", conn)

    commits["dt"] = _to_dt_series(commits["committed_at"])
    commits = commits.dropna(subset=["dt"])

    issues["created_dt"] = _to_dt_series(issues["created_at"])
    issues["closed_dt"] = _to_dt_series(issues["closed_at"])
    issues["resp_dt"] = _to_dt_series(issues["first_response_at"])
    issues["last_dt"] = issues[["created_dt", "closed_dt", "resp_dt"]].max(axis=1)

    prs["created_dt"] = _to_dt_series(prs["created_at"])
    prs["merged_dt"] = _to_dt_series(prs["merged_at"])
    prs["closed_dt"] = _to_dt_series(prs["closed_at"])
    prs["last_dt"] = prs[["created_dt", "merged_dt", "closed_dt"]].max(axis=1)

    releases["pub_dt"] = _to_dt_series(releases["published_at"])

    # Pre-group for fast per-repo slicing
    commits_by_repo = {rid: grp for rid, grp in commits.groupby("repo_id")}
    issues_by_repo = {rid: grp for rid, grp in issues.groupby("repo_id")}
    prs_by_repo = {rid: grp for rid, grp in prs.groupby("repo_id")}
    rels_by_repo = {rid: grp for rid, grp in releases.groupby("repo_id")}

    # Earliest fetched commit per repo (safeguard when history_complete == 0)
    earliest_commit = commits.groupby("repo_id")["dt"].min().to_dict()
    # Earliest activity covered by the 100-item UPDATED_AT DESC window (prevents truncation leakage!)
    earliest_issue_cov = issues.groupby("repo_id")["last_dt"].min().to_dict()
    earliest_pr_cov = prs.groupby("repo_id")["last_dt"].min().to_dict()
    earliest_rel_cov = releases.groupby("repo_id")["pub_dt"].min().to_dict()
    issue_counts = issues.groupby("repo_id").size().to_dict()
    pr_counts = prs.groupby("repo_id").size().to_dict()
    rel_counts = releases.groupby("repo_id").size().to_dict()

    cutoff_dts = [datetime.fromisoformat(c.replace("Z", "+00:00")).astimezone(timezone.utc) for c in CUTOFF_DATES]
    rows: list[dict] = []

    for r in repos.itertuples(index=False):
        rid = r.repo_id
        c_df = commits_by_repo.get(rid)
        if c_df is None or c_df.empty:
            continue

        i_df = issues_by_repo.get(rid)
        p_df = prs_by_repo.get(rid)
        rel_df = rels_by_repo.get(rid)
        hist_complete = bool(r.history_complete)
        min_c_dt = earliest_commit.get(rid)

        c_dt = c_df["dt"]
        c_bot = c_df["is_bot"].to_numpy()
        c_auth = c_df["author_key"].to_numpy()

        for t in cutoff_dts:
            t_30 = t - timedelta(days=30)
            t_90 = t - timedelta(days=90)
            t_180 = t - timedelta(days=180)
            t_fut = t + timedelta(days=90)

            # Skip incomplete historical windows on mega-repos to prevent fake zeros
            if not hist_complete and (min_c_dt is None or min_c_dt > t_180):
                continue

            m_30 = ((c_dt > t_30) & (c_dt <= t)).to_numpy()
            m_90 = ((c_dt > t_90) & (c_dt <= t)).to_numpy()
            m_180 = ((c_dt > t_180) & (c_dt <= t)).to_numpy()
            m_fut = ((c_dt > t) & (c_dt <= t_fut)).to_numpy()
            m_past = (c_dt <= t).to_numpy()

            commits_90d = int(m_90.sum())
            if commits_90d < 1:
                continue  # Eligibility rule: active in (T-90d, T] (human OR bot)

            commits_30d = int(m_30.sum())
            commits_180d = int(m_180.sum())

            h_30 = m_30 & (c_bot == 0)
            h_90 = m_90 & (c_bot == 0)
            h_180 = m_180 & (c_bot == 0)
            h_past = m_past & (c_bot == 0)
            h_fut = m_fut & (c_bot == 0)

            human_commits_30d = int(h_30.sum())
            human_commits_90d = int(h_90.sum())
            human_commits_180d = int(h_180.sum())
            bot_share_90d = (commits_90d - human_commits_90d) / commits_90d

            # Contributors
            auth_90 = [a for a in c_auth[m_90] if isinstance(a, str) and a]
            h_auth_90 = [a for a in c_auth[h_90] if isinstance(a, str) and a]
            h_auth_180 = [a for a in c_auth[h_180] if isinstance(a, str) and a]

            contributors_90d = len(set(auth_90))
            human_contributors_90d = len(set(h_auth_90))
            human_contributors_180d = len(set(h_auth_180))

            # Bus factor: share of human commits from single top contributor in last 90d
            if h_auth_90:
                vc = pd.Series(h_auth_90).value_counts()
                bus_factor_top1_90d = float(vc.iloc[0] / len(h_auth_90))
            else:
                bus_factor_top1_90d = 1.0  # No human commits -> maximum abandonment risk

            # Recency
            last_dt = c_dt.to_numpy()[m_past].max()
            days_since_last_commit = min(180.0, max(0.0, (t - pd.Timestamp(last_dt)).total_seconds() / 86400.0))

            if h_past.any():
                last_h_dt = c_dt.to_numpy()[h_past].max()
                days_since_last_human = min(180.0, max(0.0, (t - pd.Timestamp(last_h_dt)).total_seconds() / 86400.0))
            else:
                days_since_last_human = 180.0

            # Scale-invariant momentum & bounded recent-activity share [0, 1]
            commit_trend_ratio = commits_30d / (commits_90d / 3.0)
            human_recent_share_90d = (
                human_commits_90d / human_commits_180d if human_commits_180d > 0 else 0.0
            )

            # Pull requests: use NaN when 100-item UPDATED_AT DESC window does NOT cover (t-90d, t]!
            # (Otherwise high-velocity repos look like 0 PRs in 2025 -> spurious leakage!)
            pr_total_repo = int(r.open_prs_total + r.merged_prs_total + r.closed_prs_total)
            pr_complete = pr_counts.get(rid, 0) >= pr_total_repo
            pr_cov = earliest_pr_cov.get(rid)
            pr_window_ok = pr_complete or (pr_cov is not None and pd.notna(pr_cov) and pr_cov <= t_90)
            pr_fut_ok = pr_complete or (pr_cov is not None and pd.notna(pr_cov) and pr_cov <= t)

            future_human_merged_prs = 0
            if pr_fut_ok and p_df is not None and not p_df.empty:
                future_human_merged_prs = int(
                    ((p_df["merged_dt"] > t) & (p_df["merged_dt"] <= t_fut) & (p_df["is_bot"] == 0)).sum()
                )

            if pr_window_ok:
                if p_df is not None and not p_df.empty:
                    prs_opened_90d = float(((p_df["created_dt"] > t_90) & (p_df["created_dt"] <= t)).sum())
                    prs_merged_90d = float(((p_df["merged_dt"] > t_90) & (p_df["merged_dt"] <= t)).sum())
                else:
                    prs_opened_90d = 0.0
                    prs_merged_90d = 0.0
                pr_flow = prs_opened_90d + prs_merged_90d
                pr_merge_rate_90d = 0.0 if pr_flow == 0 else prs_merged_90d / pr_flow
            else:
                prs_opened_90d = np.nan
                prs_merged_90d = np.nan
                pr_merge_rate_90d = np.nan

            # Issues & median time to first response (same strict coverage check!)
            issue_total_repo = int(r.open_issues_total + r.closed_issues_total)
            issue_complete = issue_counts.get(rid, 0) >= issue_total_repo
            issue_cov = earliest_issue_cov.get(rid)
            issue_window_ok = issue_complete or (issue_cov is not None and pd.notna(issue_cov) and issue_cov <= t_90)

            has_resp = 0
            median_resp_h = np.nan
            if issue_window_ok:
                if i_df is not None and not i_df.empty:
                    issues_opened_90d = float(((i_df["created_dt"] > t_90) & (i_df["created_dt"] <= t)).sum())
                    issues_closed_90d = float(((i_df["closed_dt"] > t_90) & (i_df["closed_dt"] <= t)).sum())
                    resp_slice = i_df[
                        (i_df["created_dt"] > t_90)
                        & (i_df["created_dt"] <= t)
                        & (i_df["resp_dt"].notna())
                        & (i_df["resp_dt"] <= t)
                    ]
                    if not resp_slice.empty:
                        hrs = (resp_slice["resp_dt"] - resp_slice["created_dt"]).dt.total_seconds() / 3600.0
                        hrs = hrs[hrs >= 0]
                        if not hrs.empty:
                            has_resp = 1
                            median_resp_h = float(hrs.median())
                else:
                    issues_opened_90d = 0.0
                    issues_closed_90d = 0.0
                iss_flow = issues_opened_90d + issues_closed_90d
                issue_close_ratio_90d = 0.0 if iss_flow == 0 else issues_closed_90d / iss_flow
            else:
                issues_opened_90d = np.nan
                issues_closed_90d = np.nan
                issue_close_ratio_90d = np.nan

            # Releases in last 180d (strict coverage check!)
            rel_complete = rel_counts.get(rid, 0) >= int(r.releases_total)
            rel_cov = earliest_rel_cov.get(rid)
            rel_window_ok = rel_complete or (rel_cov is not None and pd.notna(rel_cov) and rel_cov <= t_180)
            if rel_window_ok:
                if rel_df is not None and not rel_df.empty:
                    releases_180d = float(((rel_df["pub_dt"] > t_180) & (rel_df["pub_dt"] <= t)).sum())
                else:
                    releases_180d = 0.0
            else:
                releases_180d = np.nan

            # Labels (always based on complete commit windows; merged PRs added when window complete)
            future_commits_90d = int(m_fut.sum())
            future_human_commits_90d = int(h_fut.sum())
            went_quiet_v1 = 1 if future_commits_90d == 0 else 0
            went_quiet_human = 1 if (future_human_commits_90d == 0 and future_human_merged_prs == 0) else 0

            rows.append({
                "repo_id": rid,
                "full_name": r.full_name,
                "primary_language": r.primary_language,
                "star_tier": r.star_tier,
                "stars_at_ingest": r.stars_at_ingest,
                "cutoff_date": t.strftime("%Y-%m-%d"),
                "commits_30d": commits_30d,
                "commits_90d": commits_90d,
                "commits_180d": commits_180d,
                "human_commits_30d": human_commits_30d,
                "human_commits_90d": human_commits_90d,
                "human_commits_180d": human_commits_180d,
                "bot_commit_share_90d": round(bot_share_90d, 4),
                "contributors_90d": contributors_90d,
                "human_contributors_90d": human_contributors_90d,
                "human_contributors_180d": human_contributors_180d,
                "bus_factor_top1_90d": round(bus_factor_top1_90d, 4),
                "days_since_last_commit": round(days_since_last_commit, 4),
                "days_since_last_human_commit": round(days_since_last_human, 4),
                "commit_trend_ratio": round(commit_trend_ratio, 4),
                "human_recent_share_90d": round(human_recent_share_90d, 4),
                "prs_opened_90d": prs_opened_90d,
                "prs_merged_90d": prs_merged_90d,
                "pr_merge_rate_90d": round(pr_merge_rate_90d, 4) if pd.notna(pr_merge_rate_90d) else np.nan,
                "issues_opened_90d": issues_opened_90d,
                "issues_closed_90d": issues_closed_90d,
                "issue_close_ratio_90d": round(issue_close_ratio_90d, 4) if pd.notna(issue_close_ratio_90d) else np.nan,
                "releases_180d": releases_180d,
                "has_response_data_90d": has_resp,
                "median_first_response_h_90d": round(median_resp_h, 2) if pd.notna(median_resp_h) else np.nan,
                "went_quiet_v1": went_quiet_v1,
                "went_quiet_human": went_quiet_human,
            })

    return pd.DataFrame(rows)


def build_weekly_metrics(conn: sqlite3.Connection) -> pd.DataFrame:
    """Build contiguous zero-filled Monday-aligned weekly metrics across repos with complete history."""
    repos = pd.read_sql_query(
        "SELECT repo_id, full_name, star_tier, primary_language FROM repos_v2 WHERE history_complete = 1;",
        conn,
    )
    commits = pd.read_sql_query("SELECT repo_id, is_bot, committed_at FROM commits_v2;", conn)
    issues = pd.read_sql_query("SELECT repo_id, created_at, closed_at FROM issues_v2;", conn)
    prs = pd.read_sql_query("SELECT repo_id, created_at, merged_at FROM prs_v2;", conn)

    valid_ids = set(repos["repo_id"])
    commits = commits[commits["repo_id"].isin(valid_ids)].copy()
    issues = issues[issues["repo_id"].isin(valid_ids)].copy()
    prs = prs[prs["repo_id"].isin(valid_ids)].copy()

    def to_monday(s: pd.Series) -> pd.Series:
        dt = pd.to_datetime(s, utc=True, errors="coerce")
        return (dt - pd.to_timedelta(dt.dt.day_of_week, unit="D")).dt.normalize().dt.tz_localize(None)

    commits["week_start"] = to_monday(commits["committed_at"])
    issues["open_week"] = to_monday(issues["created_at"])
    issues["close_week"] = to_monday(issues["closed_at"])
    prs["open_week"] = to_monday(prs["created_at"])
    prs["merge_week"] = to_monday(prs["merged_at"])

    weeks = pd.date_range("2024-06-03", "2026-12-21", freq="7D")
    idx = pd.MultiIndex.from_product([repos["repo_id"].tolist(), weeks], names=["repo_id", "week_start"])
    grid = pd.DataFrame(index=idx).reset_index()

    c_agg = (
        commits.groupby(["repo_id", "week_start"])
        .agg(commits_count=("is_bot", "size"), human_commits=("is_bot", lambda s: int((s == 0).sum())))
        .reset_index()
    )
    io_agg = issues.groupby(["repo_id", "open_week"]).size().rename("issues_opened").reset_index().rename(columns={"open_week": "week_start"})
    ic_agg = issues.dropna(subset=["close_week"]).groupby(["repo_id", "close_week"]).size().rename("issues_closed").reset_index().rename(columns={"close_week": "week_start"})
    po_agg = prs.groupby(["repo_id", "open_week"]).size().rename("prs_opened").reset_index().rename(columns={"open_week": "week_start"})
    pm_agg = prs.dropna(subset=["merge_week"]).groupby(["repo_id", "merge_week"]).size().rename("prs_merged").reset_index().rename(columns={"merge_week": "week_start"})

    wm = (
        grid.merge(c_agg, on=["repo_id", "week_start"], how="left")
        .merge(io_agg, on=["repo_id", "week_start"], how="left")
        .merge(ic_agg, on=["repo_id", "week_start"], how="left")
        .merge(po_agg, on=["repo_id", "week_start"], how="left")
        .merge(pm_agg, on=["repo_id", "week_start"], how="left")
        .fillna(0)
    )
    for col in ["commits_count", "human_commits", "issues_opened", "issues_closed", "prs_opened", "prs_merged"]:
        wm[col] = wm[col].astype(int)

    wm["net_issue_delta"] = wm["issues_opened"] - wm["issues_closed"]
    wm = wm.sort_values(["repo_id", "week_start"])
    wm["cum_issue_delta"] = wm.groupby("repo_id")["net_issue_delta"].cumsum()
    # Shift cumulative delta so minimum is >= 0 (tracks backlog trajectory cleanly!)
    min_delta = wm.groupby("repo_id")["cum_issue_delta"].transform("min")
    wm["backlog_index"] = wm["cum_issue_delta"] - min_delta

    wm = wm.merge(repos, on="repo_id", how="left")
    return wm


def main() -> None:
    FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df = build_features(conn)
        wm = build_weekly_metrics(conn)

    df.to_parquet(FEATURES_PARQUET, index=False)
    df.to_csv(FEATURES_CSV, index=False)
    wm.to_parquet(WEEKLY_PARQUET, index=False)

    print("=== V2 FEATURES SANITY CHECKS ===")
    print(f"Rows: {len(df):,} across {df['repo_id'].nunique():,} eligible repos")
    print(f"Saved: {FEATURES_PARQUET}, {FEATURES_CSV}")
    print("\nBy cutoff_date:")
    print(
        df.groupby("cutoff_date")[["went_quiet_v1", "went_quiet_human"]]
        .agg(["count", "sum", "mean"])
        .round(3)
        .to_string()
    )
    print("\nBy star_tier:")
    print(df.groupby("star_tier")[["went_quiet_v1", "went_quiet_human"]].agg(["count", "mean"]).round(3).to_string())
    print("\nBy primary_language:")
    print(df.groupby("primary_language")[["went_quiet_v1", "went_quiet_human"]].agg(["count", "mean"]).round(3).to_string())

    bot_only = df[(df["commits_90d"] >= 1) & (df["human_commits_90d"] == 0)]
    print(f"\nBot-only 'active' repo-cutoffs caught: {len(bot_only)} ({len(bot_only)/len(df)*100:.2f}%)")
    print(f"weekly_metrics_v2: {len(wm):,} rows across {wm['repo_id'].nunique():,} repos")
    wks = wm.groupby("repo_id").size()
    print(f"weeks per repo: min={wks.min()}, max={wks.max()}")


if __name__ == "__main__":
    main()
