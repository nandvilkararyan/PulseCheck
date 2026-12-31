"""Reusable GitHub GraphQL client with rate-limit awareness, retries, and repo fetcher."""

from __future__ import annotations

import json
import os
import sys
import time
from threading import Lock
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

GRAPHQL_URL = "https://api.github.com/graphql"
REQUEST_TIMEOUT = 30
MAX_RETRIES = 4
DEFAULT_SINCE = "2024-06-01T00:00:00Z"

# Shared repo snapshot query: fetches metadata, commits, issues (with first response),
# PRs (with mergedAt), and releases in a single GraphQL round-trip (~1-2 points!).
REPO_SNAPSHOT_QUERY = """
query RepoSnapshot($owner: String!, $name: String!, $since: GitTimestamp!) {
  rateLimit {
    cost
    remaining
    resetAt
  }
  repository(owner: $owner, name: $name) {
    databaseId
    nameWithOwner
    createdAt
    pushedAt
    isFork
    isArchived
    stargazerCount
    forkCount
    primaryLanguage { name }
    defaultBranchRef {
      name
      target {
        ... on Commit {
          history(first: 100, since: $since) {
            totalCount
            pageInfo { hasNextPage endCursor }
            nodes {
              oid
              committedDate
              messageHeadline
              author {
                email
                name
                user { login __typename }
              }
            }
          }
        }
      }
    }
    openIssues: issues(states: [OPEN]) { totalCount }
    closedIssues: issues(states: [CLOSED]) { totalCount }
    recentIssues: issues(first: 100, orderBy: { field: UPDATED_AT, direction: DESC }) {
      nodes {
        number
        state
        createdAt
        closedAt
        author { login __typename }
        comments(first: 1) {
          nodes {
            createdAt
            author { login __typename }
          }
        }
      }
    }
    openPRs: pullRequests(states: [OPEN]) { totalCount }
    mergedPRs: pullRequests(states: [MERGED]) { totalCount }
    closedPRs: pullRequests(states: [CLOSED]) { totalCount }
    recentPRs: pullRequests(first: 100, orderBy: { field: UPDATED_AT, direction: DESC }) {
      nodes {
        number
        state
        createdAt
        mergedAt
        closedAt
        author { login __typename }
      }
    }
    releases(first: 25, orderBy: { field: CREATED_AT, direction: DESC }) {
      totalCount
      nodes {
        tagName
        publishedAt
      }
    }
  }
}
"""

COMMITS_PAGE_QUERY = """
query CommitsPage($owner: String!, $name: String!, $since: GitTimestamp!, $after: String) {
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    defaultBranchRef {
      target {
        ... on Commit {
          history(first: 100, since: $since, after: $after) {
            pageInfo { hasNextPage endCursor }
            nodes {
              oid
              committedDate
              messageHeadline
              author {
                email
                name
                user { login __typename }
              }
            }
          }
        }
      }
    }
  }
}
"""


class GraphQLRateLimitError(RuntimeError):
    """Raised when GitHub GraphQL quota hits reserve or secondary limit."""


class GraphQLRepoNotFoundError(LookupError):
    """Raised when repository does not exist or is inaccessible."""


class GraphQLAPIError(RuntimeError):
    """Raised on unexpected GraphQL errors or network failures."""


_rate_lock = Lock()
_rate_state: dict[str, Any] = {"remaining": None, "reset_at": None}


def get_graphql_rate_state() -> dict[str, Any]:
    with _rate_lock:
        return dict(_rate_state)


def make_session() -> requests.Session:
    session = requests.Session()
    token = os.getenv("GITHUB_TOKEN")
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    session.headers.update(headers)
    return session


def graphql_post(
    session: requests.Session,
    query: str,
    variables: dict[str, Any],
    reserve: int = 100,
    sleep_on_limit: bool = True,
) -> dict[str, Any]:
    """Execute a GraphQL POST with retry/backoff and quota safety handling."""
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.post(
                GRAPHQL_URL,
                json={"query": query, "variables": variables},
                timeout=REQUEST_TIMEOUT,
            )
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(2 ** attempt)
            continue

        if resp.status_code in {502, 503, 504}:
            last_err = GraphQLAPIError(f"Transient HTTP {resp.status_code}")
            time.sleep(2 ** (attempt + 1))
            continue

        if resp.status_code in {403, 429}:
            retry_after = resp.headers.get("Retry-After")
            reset_ts = resp.headers.get("X-RateLimit-Reset")
            if not sleep_on_limit:
                raise GraphQLRateLimitError(f"GitHub GraphQL rate limited (HTTP {resp.status_code}).")
            wait_s = int(retry_after) if retry_after and retry_after.isdigit() else (
                max(5, int(reset_ts) - int(time.time()) + 5) if reset_ts else 2 ** (attempt + 2)
            )
            print(f"[graphql-limit] HTTP {resp.status_code}, sleeping {wait_s}s...")
            time.sleep(min(wait_s, 300))
            continue

        if resp.status_code == 401:
            raise GraphQLAPIError("Unauthorized (HTTP 401): check GITHUB_TOKEN.")

        if resp.status_code >= 400:
            raise GraphQLAPIError(f"GraphQL HTTP {resp.status_code}: {resp.text[:250]}")

        body = resp.json()
        data = body.get("data") or {}
        rl = data.get("rateLimit")
        if rl:
            with _rate_lock:
                _rate_state["remaining"] = rl.get("remaining")
                _rate_state["reset_at"] = rl.get("resetAt")
            if rl.get("remaining") is not None and rl["remaining"] <= reserve:
                if not sleep_on_limit:
                    raise GraphQLRateLimitError(
                        f"GraphQL quota reserve hit ({rl['remaining']} remaining)."
                    )
                print(f"[graphql-reserve] remaining={rl['remaining']}, sleeping 60s...")
                time.sleep(60)

        errors = body.get("errors")
        if errors:
            types = {e.get("type") for e in errors}
            if "NOT_FOUND" in types and not data.get("repository"):
                raise GraphQLRepoNotFoundError(errors[0].get("message", "Repository not found."))
            if "RATE_LIMITED" in types:
                if not sleep_on_limit:
                    raise GraphQLRateLimitError(errors[0].get("message", "Rate limited."))
                time.sleep(60)
                continue
            # Partial data is sometimes still usable (e.g., null branch on empty repo)
            if not data:
                raise GraphQLAPIError(json.dumps(errors)[:300])

        return data

    raise GraphQLAPIError(f"GraphQL request failed after {MAX_RETRIES} retries: {last_err}")


def fetch_repo_snapshot(
    session: requests.Session,
    owner: str,
    name: str,
    since: str = DEFAULT_SINCE,
    max_extra_commit_pages: int = 2,
    reserve: int = 100,
    sleep_on_limit: bool = True,
) -> dict[str, Any]:
    """Fetch complete repo metadata, commits (up to 100 + extra pages), issues, PRs, and releases."""
    data = graphql_post(
        session,
        REPO_SNAPSHOT_QUERY,
        {"owner": owner, "name": name, "since": since},
        reserve=reserve,
        sleep_on_limit=sleep_on_limit,
    )
    repo = data.get("repository")
    if repo is None:
        raise GraphQLRepoNotFoundError(f"Repository '{owner}/{name}' not found.")

    # Optional extra commit pages so active repos have rich history
    branch = repo.get("defaultBranchRef") or {}
    history = ((branch.get("target") or {}).get("history")) or {}
    commits = list(history.get("nodes") or [])
    page_info = history.get("pageInfo") or {}
    total_commits = int(history.get("totalCount") or len(commits))
    complete = not bool(page_info.get("hasNextPage"))

    cursor = page_info.get("endCursor")
    for _ in range(max_extra_commit_pages):
        if complete or not cursor:
            break
        page_data = graphql_post(
            session,
            COMMITS_PAGE_QUERY,
            {"owner": owner, "name": name, "since": since, "after": cursor},
            reserve=reserve,
            sleep_on_limit=sleep_on_limit,
        )
        p_hist = (((page_data.get("repository") or {}).get("defaultBranchRef") or {}).get("target") or {}).get("history") or {}
        commits.extend(p_hist.get("nodes") or [])
        pi = p_hist.get("pageInfo") or {}
        complete = not bool(pi.get("hasNextPage"))
        cursor = pi.get("endCursor")

    repo["_commits"] = commits
    repo["_commits_total"] = total_commits
    repo["_history_complete"] = complete
    repo["_rate_limit"] = data.get("rateLimit") or {}
    return repo


def _main() -> None:
    slug = sys.argv[1] if len(sys.argv) > 1 else "pallets/click"
    owner, name = slug.split("/", 1)
    session = make_session()
    snap = fetch_repo_snapshot(session, owner, name, max_extra_commit_pages=1, sleep_on_limit=False)
    print(
        json.dumps(
            {
                "repo": snap["nameWithOwner"],
                "language": (snap.get("primaryLanguage") or {}).get("name"),
                "stars": snap["stargazerCount"],
                "commits_fetched": len(snap["_commits"]),
                "commits_total_since": snap["_commits_total"],
                "history_complete": snap["_history_complete"],
                "recent_issues": len((snap.get("recentIssues") or {}).get("nodes") or []),
                "recent_prs": len((snap.get("recentPRs") or {}).get("nodes") or []),
                "releases_total": (snap.get("releases") or {}).get("totalCount"),
                "rate_limit": snap["_rate_limit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
