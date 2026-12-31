"""Live GitHub GraphQL feature extraction for PulseCheck v2.

Shares src/v2/bots.py and src/v2/graphql_client.py with offline training to guarantee
zero training-serving skew. Uses ~1-3 GraphQL points per repo check instead of 6-18 REST calls.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.v2.bots import contributor_key, is_bot_author
from src.v2.graphql_client import (
    DEFAULT_SINCE,
    GraphQLAPIError,
    GraphQLRateLimitError,
    GraphQLRepoNotFoundError,
    fetch_repo_snapshot,
    make_session,
)


def _star_tier_for(stars: int) -> str:
    if stars < 50:
        return "micro"
    if stars < 500:
        return "small"
    if stars < 5000:
        return "medium"
    return "large"


def _parse_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _format_feature_value(feature: str, raw: float | int | None) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "n/a"
    if feature.startswith("days_since_"):
        return f"{float(raw):.1f}d"
    if feature in {"bot_commit_share_90d", "bus_factor_top1_90d", "pr_merge_rate_90d", "issue_close_ratio_90d", "human_recent_share_90d"}:
        return f"{round(float(raw) * 100)}%"
    if feature == "commit_trend_ratio":
        return f"{float(raw):.2f}x"
    if feature == "median_first_response_h_90d":
        hrs = float(raw)
        return f"{hrs / 24:.1f}d" if hrs >= 48 else f"{hrs:.1f}h"
    return str(int(round(float(raw))))


def compute_top_drivers(
    artifact: dict[str, Any],
    features: dict[str, float | int | None],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Compute exact closed-form linear SHAP contributions for the shipped LogReg pipeline.

    Zero runtime dependency on the `shap` package (fast, ~0.05ms, ideal for slim Docker images).
    """
    model = artifact["model"]
    feature_cols: list[str] = artifact["feature_cols"]
    labels: dict[str, str] = artifact.get("feature_labels", {})

    if not hasattr(model, "named_steps") or "clf" not in model.named_steps:
        return []

    imp = model.named_steps["imputer"]
    sc = model.named_steps["scaler"]
    clf = model.named_steps["clf"]

    x_raw = np.array(
        [[np.nan if features.get(c) is None else float(features[c]) for c in feature_cols]],
        dtype=float,
    )
    x_imp = imp.transform(x_raw)
    z = sc.transform(x_imp)[0]
    contribs = clf.coef_[0] * z

    ranked = sorted(
        zip(feature_cols, contribs),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )
    max_abs = max((abs(float(c)) for _, c in ranked[:top_k]), default=1.0) or 1.0

    drivers: list[dict[str, Any]] = []
    for col, c_val in ranked[:top_k]:
        c_float = float(c_val)
        if abs(c_float) < 1e-4:
            continue
        drivers.append({
            "feature": col,
            "label": labels.get(col, col),
            "value": _format_feature_value(col, features.get(col)),
            "direction": "increases_risk" if c_float > 0 else "reduces_risk",
            "contribution": round(c_float, 3),
            "strength": round(abs(c_float) / max_abs, 3),
        })
    return drivers


def apply_calibrator(artifact: dict[str, Any], raw_prob: float) -> float:
    cal = artifact.get("calibrator")
    if cal is None:
        return float(raw_prob)
    eps = 1e-6
    p = float(np.clip(raw_prob, eps, 1.0 - eps))
    logit = np.array([[np.log(p / (1.0 - p))]], dtype=float)
    return float(cal.predict_proba(logit)[0, 1])


def fetch_live_features_v2(
    owner: str,
    repo: str,
    max_extra_commit_pages: int = 3,
    reserve: int = 200,
) -> dict[str, Any]:
    """Fetch live GraphQL snapshot and compute the exact 24 PulseCheck v2 features."""
    session = make_session()
    t = datetime.now(timezone.utc)
    t_30 = t - timedelta(days=30)
    t_90 = t - timedelta(days=90)
    t_180 = t - timedelta(days=180)
    since_iso = max(t_180.strftime("%Y-%m-%dT%H:%M:%SZ"), DEFAULT_SINCE)

    # Sleep disabled at serving time so users get instant 429 + stale cache fallback
    snap = fetch_repo_snapshot(
        session,
        owner,
        repo,
        since=since_iso,
        max_extra_commit_pages=max_extra_commit_pages,
        reserve=reserve,
        sleep_on_limit=False,
    )

    stars = int(snap.get("stargazerCount") or 0)
    tier = _star_tier_for(stars)
    language = (snap.get("primaryLanguage") or {}).get("name") or "Unknown"
    full_name = snap["nameWithOwner"]
    history_complete = bool(snap.get("_history_complete"))

    commits_30d = 0
    commits_90d = 0
    commits_180d = 0
    human_30d = 0
    human_90d = 0
    human_180d = 0
    auth_90: list[str] = []
    h_auth_90: list[str] = []
    h_auth_180: list[str] = []
    last_commit_dt: datetime | None = None
    last_human_dt: datetime | None = None

    for c in snap.get("_commits") or []:
        c_dt = _parse_dt(c.get("committedDate"))
        if c_dt is None or c_dt > t:
            continue
        author = c.get("author") or {}
        user = author.get("user") or {}
        login = user.get("login")
        typename = user.get("__typename")
        email = author.get("email")
        bot = is_bot_author(login=login, email=email, typename=typename)
        key = contributor_key(login=login, email=email)

        if last_commit_dt is None or c_dt > last_commit_dt:
            last_commit_dt = c_dt
        if not bot and (last_human_dt is None or c_dt > last_human_dt):
            last_human_dt = c_dt

        if c_dt > t_180:
            commits_180d += 1
            if not bot:
                human_180d += 1
                if key:
                    h_auth_180.append(key)
        if c_dt > t_90:
            commits_90d += 1
            if key:
                auth_90.append(key)
            if not bot:
                human_90d += 1
                if key:
                    h_auth_90.append(key)
        if c_dt > t_30:
            commits_30d += 1
            if not bot:
                human_30d += 1

    # Fallback if commits_total_since > fetched commits on mega-repos
    total_since = int(snap.get("_commits_total") or commits_180d)
    if not history_complete and total_since > commits_180d:
        commits_180d = max(commits_180d, total_since)

    bot_share_90d = (commits_90d - human_90d) / commits_90d if commits_90d > 0 else 0.0
    if h_auth_90:
        top_count = Counter(h_auth_90).most_common(1)[0][1]
        bus_factor = float(top_count / len(h_auth_90))
    else:
        bus_factor = 1.0

    days_since_commit = min(180.0, max(0.0, (t - last_commit_dt).total_seconds() / 86400.0)) if last_commit_dt else 180.0
    days_since_human = min(180.0, max(0.0, (t - last_human_dt).total_seconds() / 86400.0)) if last_human_dt else 180.0
    commit_trend = commits_30d / (commits_90d / 3.0) if commits_90d >= 1 else 0.0
    human_recent_share = human_90d / human_180d if human_180d > 0 else 0.0

    # PRs with exact coverage check matching build_features_v2.py
    pr_nodes = (snap.get("recentPRs") or {}).get("nodes") or []
    pr_total = int(
        ((snap.get("openPRs") or {}).get("totalCount") or 0)
        + ((snap.get("mergedPRs") or {}).get("totalCount") or 0)
        + ((snap.get("closedPRs") or {}).get("totalCount") or 0)
    )
    pr_dates = [
        max(d for d in (_parse_dt(p.get("createdAt")), _parse_dt(p.get("mergedAt")), _parse_dt(p.get("closedAt"))) if d is not None)
        for p in pr_nodes
        if _parse_dt(p.get("createdAt")) is not None
    ]
    pr_ok = len(pr_nodes) >= pr_total or (pr_dates and min(pr_dates) <= t_90)
    if pr_ok:
        prs_opened_90d: float | None = float(sum(1 for p in pr_nodes if (dt := _parse_dt(p.get("createdAt"))) and t_90 < dt <= t))
        prs_merged_90d: float | None = float(sum(1 for p in pr_nodes if (dt := _parse_dt(p.get("mergedAt"))) and t_90 < dt <= t))
        pr_flow = prs_opened_90d + prs_merged_90d
        pr_merge_rate_90d: float | None = 0.0 if pr_flow == 0 else prs_merged_90d / pr_flow
    else:
        prs_opened_90d = None
        prs_merged_90d = None
        pr_merge_rate_90d = None

    # Issues & median time to first response (exact coverage check)
    iss_nodes = (snap.get("recentIssues") or {}).get("nodes") or []
    iss_total = int(
        ((snap.get("openIssues") or {}).get("totalCount") or 0)
        + ((snap.get("closedIssues") or {}).get("totalCount") or 0)
    )
    iss_last_dates = []
    for iss in iss_nodes:
        c_dt = _parse_dt(iss.get("createdAt"))
        if c_dt is None:
            continue
        cl_dt = _parse_dt(iss.get("closedAt"))
        first_cmts = ((iss.get("comments") or {}).get("nodes") or [])
        r_dt = _parse_dt(first_cmts[0].get("createdAt")) if first_cmts else None
        iss_last_dates.append(max(d for d in (c_dt, cl_dt, r_dt) if d is not None))

    iss_ok = len(iss_nodes) >= iss_total or (iss_last_dates and min(iss_last_dates) <= t_90)
    has_resp = 0
    median_resp_h: float | None = None
    if iss_ok:
        issues_opened_90d: float | None = float(sum(1 for iss in iss_nodes if (dt := _parse_dt(iss.get("createdAt"))) and t_90 < dt <= t))
        issues_closed_90d: float | None = float(sum(1 for iss in iss_nodes if (dt := _parse_dt(iss.get("closedAt"))) and t_90 < dt <= t))
        iss_flow = issues_opened_90d + issues_closed_90d
        issue_close_ratio_90d: float | None = 0.0 if iss_flow == 0 else issues_closed_90d / iss_flow

        hrs = []
        for iss in iss_nodes:
            c_dt = _parse_dt(iss.get("createdAt"))
            first_cmts = ((iss.get("comments") or {}).get("nodes") or [])
            r_dt = _parse_dt(first_cmts[0].get("createdAt")) if first_cmts else None
            if c_dt and r_dt and t_90 < c_dt <= t and r_dt <= t and r_dt >= c_dt:
                hrs.append((r_dt - c_dt).total_seconds() / 3600.0)
        if hrs:
            has_resp = 1
            median_resp_h = float(np.median(hrs))
    else:
        issues_opened_90d = None
        issues_closed_90d = None
        issue_close_ratio_90d = None

    # Releases in last 180d
    rel_nodes = (snap.get("releases") or {}).get("nodes") or []
    rel_total = int((snap.get("releases") or {}).get("totalCount") or 0)
    rel_dates = [_parse_dt(r.get("publishedAt")) for r in rel_nodes if _parse_dt(r.get("publishedAt")) is not None]
    rel_ok = len(rel_nodes) >= rel_total or (rel_dates and min(rel_dates) <= t_180)
    releases_180d: float | None = (
        float(sum(1 for d in rel_dates if t_180 < d <= t)) if rel_ok else None
    )

    features: dict[str, float | int | None] = {
        "commits_30d": int(commits_30d),
        "commits_90d": int(commits_90d),
        "commits_180d": int(commits_180d),
        "human_commits_30d": int(human_30d),
        "human_commits_90d": int(human_90d),
        "human_commits_180d": int(human_180d),
        "bot_commit_share_90d": round(bot_share_90d, 4),
        "contributors_90d": int(len(set(auth_90))),
        "human_contributors_90d": int(len(set(h_auth_90))),
        "human_contributors_180d": int(len(set(h_auth_180))),
        "bus_factor_top1_90d": round(bus_factor, 4),
        "days_since_last_commit": round(days_since_commit, 4),
        "days_since_last_human_commit": round(days_since_human, 4),
        "commit_trend_ratio": round(commit_trend, 4),
        "human_recent_share_90d": round(human_recent_share, 4),
        "prs_opened_90d": None if prs_opened_90d is None else int(prs_opened_90d),
        "prs_merged_90d": None if prs_merged_90d is None else int(prs_merged_90d),
        "pr_merge_rate_90d": None if pr_merge_rate_90d is None else round(pr_merge_rate_90d, 4),
        "issues_opened_90d": None if issues_opened_90d is None else int(issues_opened_90d),
        "issues_closed_90d": None if issues_closed_90d is None else int(issues_closed_90d),
        "issue_close_ratio_90d": None if issue_close_ratio_90d is None else round(issue_close_ratio_90d, 4),
        "releases_180d": None if releases_180d is None else int(releases_180d),
        "has_response_data_90d": int(has_resp),
        "median_first_response_h_90d": None if median_resp_h is None else round(median_resp_h, 2),
    }

    return {
        "full_name": full_name,
        "primary_language": language,
        "star_tier": tier,
        "stars": stars,
        "open_issues_total": int((snap.get("openIssues") or {}).get("totalCount") or 0),
        "open_prs_total": int((snap.get("openPRs") or {}).get("totalCount") or 0),
        "commits_90d": int(commits_90d),
        "human_commits_90d": int(human_90d),
        "history_complete": history_complete,
        "features": features,
        "checked_at": t.isoformat(),
    }


__all__ = [
    "GraphQLAPIError",
    "GraphQLRateLimitError",
    "GraphQLRepoNotFoundError",
    "apply_calibrator",
    "compute_top_drivers",
    "fetch_live_features_v2",
]
