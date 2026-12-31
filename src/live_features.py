"""Live GitHub feature extraction matching src/build_features.py exactly."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta, timezone
from threading import Lock
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

load_dotenv()

GITHUB_API_BASE = "https://api.github.com"
MAX_PAGES = int(os.getenv("GITHUB_MAX_PAGES", "6"))
REQUEST_TIMEOUT = 20
# Stop making live calls before the token hits zero so personal workflows stay safe
RATE_LIMIT_RESERVE = int(os.getenv("GITHUB_RATE_LIMIT_RESERVE", "200"))
VALID_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_rate_lock = Lock()
_rate_state: dict[str, int | None] = {"remaining": None, "reset_ts": None}


def get_github_rate_state() -> dict[str, int | None]:
    """Return the most recently observed GitHub API rate-limit metadata."""
    with _rate_lock:
        return dict(_rate_state)


def _check_rate_reserve() -> None:
    with _rate_lock:
        remaining = _rate_state["remaining"]
        reset_ts = _rate_state["reset_ts"]
    if remaining is None or reset_ts is None:
        return
    now = int(time.time())
    if now >= reset_ts:
        with _rate_lock:
            _rate_state["remaining"] = None
            _rate_state["reset_ts"] = None
        return
    if remaining <= RATE_LIMIT_RESERVE:
        wait_s = max(1, reset_ts - now)
        raise GitHubRateLimitError(
            f"GitHub API quota safety reserve reached ({remaining} calls left). "
            f"Try again in ~{max(1, wait_s // 60)} min."
        )


class InvalidRepoError(ValueError):
    """Raised when the supplied repository URL or slug is malformed."""


class RepoNotFoundError(LookupError):
    """Raised when GitHub returns 404 for the requested repository."""


class GitHubRateLimitError(RuntimeError):
    """Raised when GitHub API rate limit is exhausted."""


class GitHubAPIError(RuntimeError):
    """Raised on unexpected GitHub API or network failures."""


def parse_repo_identifier(raw: str) -> tuple[str, str]:
    """Parse 'owner/repo' or a GitHub URL into (owner, repo)."""
    text = (raw or "").strip()
    if not text:
        raise InvalidRepoError("Repository URL or 'owner/repo' cannot be empty.")

    if "://" in text or text.lower().startswith("github.com/"):
        candidate = text if "://" in text else f"https://{text}"
        parsed = urlparse(candidate)
        if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
            raise InvalidRepoError("URL must point to github.com.")
        parts = [p for p in parsed.path.split("/") if p]
    else:
        parts = [p for p in text.strip("/").split("/") if p]

    if len(parts) < 2:
        raise InvalidRepoError(
            "Expected 'owner/repo' or 'https://github.com/owner/repo'."
        )

    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if (
        not owner
        or not repo
        or owner in {".", ".."}
        or repo in {".", ".."}
        or not VALID_SEGMENT_RE.match(owner)
        or not VALID_SEGMENT_RE.match(repo)
    ):
        raise InvalidRepoError(f"Invalid GitHub repository identifier: '{raw}'.")

    return owner, repo


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _make_session() -> requests.Session:
    session = requests.Session()
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    session.headers.update(headers)
    return session


def _github_get(
    session: requests.Session, url: str, params: dict | None = None
) -> requests.Response:
    _check_rate_reserve()
    try:
        resp = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise GitHubAPIError(f"Could not reach GitHub API: {exc}") from exc

    rem_hdr = resp.headers.get("X-RateLimit-Remaining")
    reset_hdr = resp.headers.get("X-RateLimit-Reset")
    if rem_hdr is not None and reset_hdr is not None:
        try:
            with _rate_lock:
                _rate_state["remaining"] = int(rem_hdr)
                _rate_state["reset_ts"] = int(reset_hdr)
        except ValueError:
            pass

    if resp.status_code == 404:
        raise RepoNotFoundError("Repository not found or is private on GitHub.")
    if resp.status_code == 409 and "/commits" in url:
        return resp  # Empty repository quirk
    if resp.status_code == 429 or (
        resp.status_code == 403
        and resp.headers.get("X-RateLimit-Remaining") == "0"
    ):
        reset_ts = resp.headers.get("X-RateLimit-Reset")
        hint = f" Resets at Unix {reset_ts}." if reset_ts else ""
        raise GitHubRateLimitError(f"GitHub API rate limit exceeded.{hint}")
    if resp.status_code >= 400:
        raise GitHubAPIError(
            f"GitHub API returned HTTP {resp.status_code}: {resp.text[:200]}"
        )
    return resp


def _paginate(
    session: requests.Session,
    url: str,
    params: dict,
    max_pages: int = MAX_PAGES,
) -> tuple[list[dict], bool]:
    items: list[dict] = []
    next_url: str | None = url
    next_params: dict | None = params
    truncated = False

    for page_idx in range(max_pages):
        resp = _github_get(session, next_url, params=next_params)
        if resp.status_code == 409:
            return [], False
        page = resp.json()
        if not isinstance(page, list) or not page:
            break
        items.extend(page)

        link_next = resp.links.get("next", {}).get("url")
        if not link_next:
            break
        if page_idx == max_pages - 1:
            truncated = True
            break
        next_url = link_next
        next_params = None  # next URL already carries query params

    return items, truncated


def fetch_live_features(
    owner: str, repo: str, max_pages: int = MAX_PAGES
) -> dict:
    """Fetch recent GitHub activity and compute the exact 13 training features.

    Returns a dict containing:
      - full_name: canonical 'owner/repo'
      - features: dict of the 13 model features (matches src/build_features.py)
      - commits_90d: raw int (convenience for OOD short-circuit)
      - truncated: bool (True if any endpoint hit max_pages)
      - checked_at: UTC ISO timestamp used as cutoff t
    """
    session = _make_session()
    t = datetime.now(timezone.utc)
    t_30 = t - timedelta(days=30)
    t_90 = t - timedelta(days=90)
    t_180 = t - timedelta(days=180)
    since_180 = t_180.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Validate repo exists and get canonical casing
    repo_meta = _github_get(session, f"{GITHUB_API_BASE}/repos/{owner}/{repo}").json()
    full_name = repo_meta.get("full_name", f"{owner}/{repo}")

    # 1. Commits in the last 180 days (uses committer.date to match src/ingest.py)
    commits, commits_trunc = _paginate(
        session,
        f"{GITHUB_API_BASE}/repos/{full_name}/commits",
        params={"since": since_180, "per_page": 100},
        max_pages=max_pages,
    )

    commits_30d = 0
    commits_90d = 0
    commits_180d = 0
    contrib_30d: set[str] = set()
    contrib_90d: set[str] = set()
    contrib_180d: set[str] = set()
    last_commit_at: datetime | None = None

    for item in commits:
        committed_at = _parse_iso(
            ((item.get("commit") or {}).get("committer") or {}).get("date")
        )
        if committed_at is None or committed_at > t:
            continue

        if last_commit_at is None or committed_at > last_commit_at:
            last_commit_at = committed_at

        # Matches PostgreSQL: COALESCE(NULLIF(author_login, ''), author_email)
        login = (item.get("author") or {}).get("login")
        email = ((item.get("commit") or {}).get("author") or {}).get("email")
        contributor = login if login else email

        if committed_at > t_180:
            commits_180d += 1
            if contributor:
                contrib_180d.add(contributor)
        if committed_at > t_90:
            commits_90d += 1
            if contributor:
                contrib_90d.add(contributor)
        if committed_at > t_30:
            commits_30d += 1
            if contributor:
                contrib_30d.add(contributor)

    # 2. Issues & PRs: updated since t-180d + all currently open (catches stale backlog)
    issues_recent, recent_trunc = _paginate(
        session,
        f"{GITHUB_API_BASE}/repos/{full_name}/issues",
        params={"state": "all", "since": since_180, "per_page": 100},
        max_pages=max_pages,
    )
    issues_open, open_trunc = _paginate(
        session,
        f"{GITHUB_API_BASE}/repos/{full_name}/issues",
        params={"state": "open", "per_page": 100},
        max_pages=max_pages,
    )

    issues_by_num: dict[int, dict] = {}
    for item in issues_recent:
        issues_by_num[item["number"]] = item
    for item in issues_open:
        issues_by_num[item["number"]] = item

    open_issues_at_cutoff = 0
    open_prs_at_cutoff = 0
    issues_opened_90d = 0
    issues_closed_90d = 0

    for item in issues_by_num.values():
        is_pr = "pull_request" in item
        created_at = _parse_iso(item.get("created_at"))
        closed_at = _parse_iso(item.get("closed_at"))
        if created_at is None:
            continue

        # Exact time-travel formula from src/build_features.py
        if created_at <= t and (closed_at is None or closed_at > t):
            if is_pr:
                open_prs_at_cutoff += 1
            else:
                open_issues_at_cutoff += 1

        if not is_pr:
            if t_90 < created_at <= t:
                issues_opened_90d += 1
            if closed_at is not None and t_90 < closed_at <= t:
                issues_closed_90d += 1

    # Derived features matching src/build_features.py
    total_issue_flow = issues_opened_90d + issues_closed_90d
    issue_close_ratio_90d = (
        0.0 if total_issue_flow == 0 else issues_closed_90d / total_issue_flow
    )

    days_since_last_commit = (
        (t - last_commit_at).total_seconds() / 86400.0
        if last_commit_at is not None
        else 180.0
    )

    commit_trend_ratio = (
        commits_30d / (commits_90d / 3.0) if commits_90d >= 1 else 0.0
    )

    features = {
        "commits_30d": int(commits_30d),
        "commits_90d": int(commits_90d),
        "commits_180d": int(commits_180d),
        "contributors_30d": int(len(contrib_30d)),
        "contributors_90d": int(len(contrib_90d)),
        "contributors_180d": int(len(contrib_180d)),
        "days_since_last_commit": round(days_since_last_commit, 4),
        "open_issues_at_cutoff": int(open_issues_at_cutoff),
        "open_prs_at_cutoff": int(open_prs_at_cutoff),
        "issues_opened_90d": int(issues_opened_90d),
        "issues_closed_90d": int(issues_closed_90d),
        "issue_close_ratio_90d": round(issue_close_ratio_90d, 4),
        "commit_trend_ratio": round(commit_trend_ratio, 4),
    }

    return {
        "full_name": full_name,
        "features": features,
        "commits_90d": int(commits_90d),
        "truncated": bool(commits_trunc or recent_trunc or open_trunc),
        "checked_at": t.isoformat(),
    }
