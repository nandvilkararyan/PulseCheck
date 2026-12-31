"""Resumable, bot-aware GitHub GraphQL batch ingester for PulseCheck v2.

Stores data in SQLite (data/v2/pulsecheck_v2.db, WAL mode) so v2 works offline without
requiring Docker/Postgres to be open during ingestion.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from src.v2.bots import contributor_key, is_bot_author
from src.v2.graphql_client import (
    DEFAULT_SINCE,
    GraphQLAPIError,
    GraphQLRateLimitError,
    GraphQLRepoNotFoundError,
    fetch_repo_snapshot,
    make_session,
)

COHORT_CSV = Path("data/v2/cohort_v2.csv")
DB_PATH = Path("data/v2/pulsecheck_v2.db")
SCHEMA_PATH = Path(__file__).parent / "schema_v2.sql"
FAILED_LOG = Path("data/v2/failed_repos_v2.txt")


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()


def star_tier_for(stars: int) -> str:
    if stars < 50:
        return "micro"
    if stars < 500:
        return "small"
    if stars < 5000:
        return "medium"
    return "large"


def upsert_snapshot(conn: sqlite3.Connection, snap: dict, star_tier_hint: str | None = None) -> tuple[int, int, int]:
    repo_id = int(snap["databaseId"])
    stars = int(snap.get("stargazerCount") or 0)
    tier = star_tier_hint or star_tier_for(stars)
    lang = (snap.get("primaryLanguage") or {}).get("name") or "Unknown"
    now_iso = datetime.now(timezone.utc).isoformat()
    branch_name = (snap.get("defaultBranchRef") or {}).get("name")

    conn.execute(
        """
        INSERT INTO repos_v2 (
            repo_id, full_name, primary_language, star_tier, stars_at_ingest,
            forks_count, is_fork, is_archived, created_at, pushed_at, default_branch,
            open_issues_total, closed_issues_total, open_prs_total, merged_prs_total,
            closed_prs_total, releases_total, history_complete, ingested_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(repo_id) DO UPDATE SET
            full_name = excluded.full_name,
            primary_language = excluded.primary_language,
            star_tier = excluded.star_tier,
            stars_at_ingest = excluded.stars_at_ingest,
            forks_count = excluded.forks_count,
            is_fork = excluded.is_fork,
            is_archived = excluded.is_archived,
            pushed_at = excluded.pushed_at,
            default_branch = excluded.default_branch,
            open_issues_total = excluded.open_issues_total,
            closed_issues_total = excluded.closed_issues_total,
            open_prs_total = excluded.open_prs_total,
            merged_prs_total = excluded.merged_prs_total,
            closed_prs_total = excluded.closed_prs_total,
            releases_total = excluded.releases_total,
            history_complete = excluded.history_complete,
            ingested_at = excluded.ingested_at;
        """,
        (
            repo_id,
            snap["nameWithOwner"],
            lang,
            tier,
            stars,
            int(snap.get("forkCount") or 0),
            1 if snap.get("isFork") else 0,
            1 if snap.get("isArchived") else 0,
            snap.get("createdAt"),
            snap.get("pushedAt"),
            branch_name,
            int((snap.get("openIssues") or {}).get("totalCount") or 0),
            int((snap.get("closedIssues") or {}).get("totalCount") or 0),
            int((snap.get("openPRs") or {}).get("totalCount") or 0),
            int((snap.get("mergedPRs") or {}).get("totalCount") or 0),
            int((snap.get("closedPRs") or {}).get("totalCount") or 0),
            int((snap.get("releases") or {}).get("totalCount") or 0),
            1 if snap.get("_history_complete") else 0,
            now_iso,
        ),
    )

    commit_rows = []
    for c in snap.get("_commits") or []:
        oid = c.get("oid")
        c_date = c.get("committedDate")
        if not oid or not c_date:
            continue
        author = c.get("author") or {}
        user = author.get("user") or {}
        login = user.get("login")
        typename = user.get("__typename")
        email = author.get("email")
        bot_flag = 1 if is_bot_author(login=login, email=email, typename=typename) else 0
        commit_rows.append((
            repo_id,
            oid,
            contributor_key(login=login, email=email),
            login,
            email,
            bot_flag,
            c_date,
            c.get("messageHeadline"),
        ))
    if commit_rows:
        conn.executemany(
            """
            INSERT OR IGNORE INTO commits_v2 (
                repo_id, oid, author_key, author_login, author_email, is_bot, committed_at, headline
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            commit_rows,
        )

    issue_rows = []
    for iss in ((snap.get("recentIssues") or {}).get("nodes") or []):
        num = iss.get("number")
        created_at = iss.get("createdAt")
        if num is None or not created_at:
            continue
        author = iss.get("author") or {}
        login = author.get("login")
        bot_flag = 1 if is_bot_author(login=login, typename=author.get("__typename")) else 0
        first_comments = ((iss.get("comments") or {}).get("nodes") or [])
        first_resp = first_comments[0].get("createdAt") if first_comments else None
        issue_rows.append((
            repo_id,
            int(num),
            (iss.get("state") or "OPEN").lower(),
            login,
            bot_flag,
            created_at,
            iss.get("closedAt"),
            first_resp,
        ))
    if issue_rows:
        conn.executemany(
            """
            INSERT INTO issues_v2 (
                repo_id, number, state, author_login, is_bot, created_at, closed_at, first_response_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo_id, number) DO UPDATE SET
                state = excluded.state,
                closed_at = excluded.closed_at,
                first_response_at = COALESCE(excluded.first_response_at, issues_v2.first_response_at);
            """,
            issue_rows,
        )

    pr_rows = []
    for pr in ((snap.get("recentPRs") or {}).get("nodes") or []):
        num = pr.get("number")
        created_at = pr.get("createdAt")
        if num is None or not created_at:
            continue
        author = pr.get("author") or {}
        login = author.get("login")
        bot_flag = 1 if is_bot_author(login=login, typename=author.get("__typename")) else 0
        pr_rows.append((
            repo_id,
            int(num),
            (pr.get("state") or "OPEN").lower(),
            login,
            bot_flag,
            created_at,
            pr.get("mergedAt"),
            pr.get("closedAt"),
        ))
    if pr_rows:
        conn.executemany(
            """
            INSERT INTO prs_v2 (
                repo_id, number, state, author_login, is_bot, created_at, merged_at, closed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo_id, number) DO UPDATE SET
                state = excluded.state,
                merged_at = excluded.merged_at,
                closed_at = excluded.closed_at;
            """,
            pr_rows,
        )

    rel_rows = []
    for rel in ((snap.get("releases") or {}).get("nodes") or []):
        tag = rel.get("tagName")
        pub = rel.get("publishedAt")
        if not tag or not pub:
            continue
        rel_rows.append((repo_id, tag, pub))
    if rel_rows:
        conn.executemany(
            """
            INSERT OR IGNORE INTO releases_v2 (repo_id, tag_name, published_at)
            VALUES (?, ?, ?);
            """,
            rel_rows,
        )

    conn.commit()
    return len(commit_rows), len(issue_rows), len(pr_rows)


def _worker_fetch(item: dict, max_extra_commit_pages: int) -> tuple[dict, dict | None, str | None]:
    slug = item["full_name"]
    owner, name = slug.split("/", 1)
    session = make_session()
    try:
        snap = fetch_repo_snapshot(
            session,
            owner,
            name,
            since=DEFAULT_SINCE,
            max_extra_commit_pages=max_extra_commit_pages,
            reserve=200,
            sleep_on_limit=True,
        )
        return item, snap, None
    except (GraphQLRepoNotFoundError, GraphQLRateLimitError, GraphQLAPIError, Exception) as exc:
        return item, None, str(exc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for dry runs")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent GraphQL workers")
    parser.add_argument("--extra-pages", type=int, default=4, help="Extra 100-commit pages per repo")
    parser.add_argument("--force", action="store_true", help="Re-ingest already stored repos")
    args = parser.parse_args()

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with COHORT_CSV.open("r", encoding="utf-8") as f:
        cohort = list(csv.DictReader(f))
    if args.limit > 0:
        cohort = cohort[: args.limit]

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    existing: set[str] = set()
    if not args.force:
        existing = {row[0].lower() for row in conn.execute("SELECT full_name FROM repos_v2;").fetchall()}

    todo = [row for row in cohort if row["full_name"].lower() not in existing]
    print(f"Cohort total: {len(cohort)} | Already ingested: {len(existing)} | To fetch: {len(todo)}")
    if not todo:
        print("Nothing to fetch.")
        conn.close()
        return

    t0 = time.time()
    ok = 0
    failed = 0
    total_commits = 0
    total_issues = 0
    total_prs = 0
    failures: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_worker_fetch, item, args.extra_pages) for item in todo]
        for idx, fut in enumerate(as_completed(futures), start=1):
            item, snap, err = fut.result()
            if err or snap is None:
                failed += 1
                failures.append(f"{item['full_name']}\t{err}")
                if idx % 25 == 0 or failed <= 5:
                    print(f"[{idx}/{len(todo)}] FAIL {item['full_name']}: {err}")
                continue

            nc, ni, np_ = upsert_snapshot(conn, snap, star_tier_hint=item.get("star_tier"))
            ok += 1
            total_commits += nc
            total_issues += ni
            total_prs += np_
            if idx % 50 == 0 or idx == len(todo):
                elapsed = time.time() - t0
                rem = (snap.get("_rate_limit") or {}).get("remaining")
                print(
                    f"[{idx}/{len(todo)}] ok={ok} fail={failed} | "
                    f"commits={total_commits:,} issues={total_issues:,} prs={total_prs:,} | "
                    f"gql_rem={rem} | {elapsed:.1f}s"
                )

    if failures:
        with FAILED_LOG.open("a", encoding="utf-8") as f:
            f.write("\n".join(failures) + "\n")

    # Print final DB counts
    counts = {
        tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
        for tbl in ["repos_v2", "commits_v2", "issues_v2", "prs_v2", "releases_v2"]
    }
    bot_commits = conn.execute("SELECT COUNT(*) FROM commits_v2 WHERE is_bot = 1;").fetchone()[0]
    print("\n=== V2 DB SUMMARY ===")
    for k, v in counts.items():
        print(f"  {k:12s}: {v:,}")
    if counts["commits_v2"] > 0:
        print(f"  bot_commits : {bot_commits:,} ({bot_commits / counts['commits_v2'] * 100:.1f}%)")
    conn.close()


if __name__ == "__main__":
    main()
