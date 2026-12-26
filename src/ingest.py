import argparse
import csv
import os
import time
from pathlib import Path
import requests
import psycopg
from dotenv import load_dotenv

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
DATABASE_URL = os.getenv("DATABASE_URL")
SINCE = "2024-06-01T00:00:00Z"
REPOS_CSV = Path("data/repos_list.csv")
FAILED_LOG = Path("data/failed_repos.txt")
MAX_PAGES = 30


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    })
    return session


def github_get(session: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(3):
        resp = session.get(url, params=params, timeout=30)

        # Empty repo quirk on /commits
        if resp.status_code == 409 and "/commits" in url:
            return resp

        # Rate limit (403/429) or transient 5xx
        if resp.status_code in (403, 429, 502, 503, 504):
            remaining = resp.headers.get("X-RateLimit-Remaining")
            reset_ts = resp.headers.get("X-RateLimit-Reset")
            retry_after = resp.headers.get("Retry-After")

            if resp.status_code in (403, 429) and remaining == "0" and reset_ts is not None:
                sleep_s = max(0, int(reset_ts) - int(time.time())) + 5
                print(f"  [rate-limit] Exhausted. Sleeping {sleep_s}s until reset...")
                time.sleep(sleep_s)
            elif retry_after is not None:
                sleep_s = int(retry_after) + 2
                print(f"  [retry-after] HTTP {resp.status_code}. Sleeping {sleep_s}s...")
                time.sleep(sleep_s)
            else:
                sleep_s = 2 ** (attempt + 1)  # 2s -> 4s -> 8s
                print(f"  [retry {attempt + 1}/3] HTTP {resp.status_code}. Sleeping {sleep_s}s...")
                time.sleep(sleep_s)
            continue

        # Proactive rate-limit guard before hitting 0
        remaining = resp.headers.get("X-RateLimit-Remaining")
        reset_ts = resp.headers.get("X-RateLimit-Reset")
        if remaining is not None and int(remaining) < 10 and reset_ts is not None:
            sleep_s = max(0, int(reset_ts) - int(time.time())) + 5
            print(f"  [rate-limit] Remaining={remaining}. Sleeping {sleep_s}s until reset...")
            time.sleep(sleep_s)

        resp.raise_for_status()
        return resp

    resp.raise_for_status()
    return resp


def init_db(conn: psycopg.Connection) -> None:
    schema_path = Path(__file__).parent / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def repo_exists(conn: psycopg.Connection, full_name: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM repos WHERE full_name = %s;", (full_name,))
        return cur.fetchone() is not None


def ingest_repo(session: requests.Session, conn: psycopg.Connection, full_name: str) -> tuple[int, str | None]:
    url = f"https://api.github.com/repos/{full_name}"
    resp = github_get(session, url)
    data = resp.json()

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO repos (
                id, full_name, created_at, default_branch, is_fork,
                archived, stargazers_count, open_issues_count, pushed_at, ingested_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET
                full_name = EXCLUDED.full_name,
                default_branch = EXCLUDED.default_branch,
                is_fork = EXCLUDED.is_fork,
                archived = EXCLUDED.archived,
                stargazers_count = EXCLUDED.stargazers_count,
                open_issues_count = EXCLUDED.open_issues_count,
                pushed_at = EXCLUDED.pushed_at,
                ingested_at = NOW();
            """,
            (
                data["id"],
                data["full_name"],
                data.get("created_at"),
                data.get("default_branch"),
                data.get("fork"),
                data.get("archived"),
                data.get("stargazers_count"),
                data.get("open_issues_count"),
                data.get("pushed_at"),
            ),
        )
    conn.commit()
    return data["id"], resp.headers.get("X-RateLimit-Remaining")


def ingest_commits(session: requests.Session, conn: psycopg.Connection, repo_id: int, full_name: str) -> tuple[int, str | None]:
    url: str | None = f"https://api.github.com/repos/{full_name}/commits"
    params: dict | None = {"since": SINCE, "per_page": 100}
    total_fetched = 0
    remaining = None

    with conn.cursor() as cur:
        for _ in range(MAX_PAGES):
            if url is None:
                break
            resp = github_get(session, url, params=params)
            remaining = resp.headers.get("X-RateLimit-Remaining")
            if resp.status_code == 409:
                break

            items = resp.json()
            if not items:
                break

            rows = [
                (
                    repo_id,
                    item["sha"],
                    (item.get("author") or {}).get("login"),
                    (item.get("commit", {}).get("author") or {}).get("email"),
                    item["commit"]["committer"]["date"],
                    item["commit"].get("message"),
                )
                for item in items
            ]

            cur.executemany(
                """
                INSERT INTO commits (
                    repo_id, sha, author_login, author_email, committed_at, message
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (repo_id, sha) DO NOTHING;
                """,
                rows,
            )
            conn.commit()
            total_fetched += len(rows)

            url = resp.links.get("next", {}).get("url")
            params = None

    return total_fetched, remaining


def fetch_issues_pass(
    session: requests.Session,
    conn: psycopg.Connection,
    repo_id: int,
    full_name: str,
    params: dict,
    max_pages: int = MAX_PAGES,
) -> tuple[int, str | None]:
    url: str | None = f"https://api.github.com/repos/{full_name}/issues"
    total_fetched = 0
    remaining = None

    with conn.cursor() as cur:
        for _ in range(max_pages):
            if url is None:
                break
            resp = github_get(session, url, params=params)
            remaining = resp.headers.get("X-RateLimit-Remaining")
            items = resp.json()
            if not items:
                break

            rows = [
                (
                    repo_id,
                    item["number"],
                    "pull_request" in item,
                    item["state"],
                    (item.get("user") or {}).get("login"),
                    item["created_at"],
                    item["updated_at"],
                    item.get("closed_at"),
                    item.get("comments", 0),
                )
                for item in items
            ]

            cur.executemany(
                """
                INSERT INTO issues (
                    repo_id, issue_number, is_pr, state, author_login,
                    created_at, updated_at, closed_at, comments_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (repo_id, issue_number) DO UPDATE SET
                    is_pr = EXCLUDED.is_pr,
                    state = EXCLUDED.state,
                    author_login = EXCLUDED.author_login,
                    updated_at = EXCLUDED.updated_at,
                    closed_at = EXCLUDED.closed_at,
                    comments_count = EXCLUDED.comments_count;
                """,
                rows,
            )
            conn.commit()
            total_fetched += len(rows)

            url = resp.links.get("next", {}).get("url")
            params = None

    return total_fetched, remaining


def ingest_issues(session: requests.Session, conn: psycopg.Connection, repo_id: int, full_name: str) -> tuple[int, str | None]:
    # Pass 1: active/updated since 2024-06-01 (all states)
    c1, rem1 = fetch_issues_pass(
        session, conn, repo_id, full_name,
        {"state": "all", "since": SINCE, "per_page": 100},
    )
    # Pass 2: zombie open issues opened before 2024-06-01 with no updates since
    c2, rem2 = fetch_issues_pass(
        session, conn, repo_id, full_name,
        {"state": "open", "per_page": 100},
        max_pages=10,
    )
    return c1 + c2, (rem2 or rem1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-ingest GitHub repos into PostgreSQL")
    parser.add_argument("--force", action="store_true", help="Re-ingest repos already in DB")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N repos (dry run)")
    args = parser.parse_args()

    if not REPOS_CSV.exists():
        raise FileNotFoundError(f"{REPOS_CSV} not found. Run src/build_repo_list.py first.")

    with REPOS_CSV.open("r", encoding="utf-8") as f:
        repos = [row["full_name"] for row in csv.DictReader(f)]

    if args.limit is not None:
        repos = repos[: args.limit]

    FAILED_LOG.parent.mkdir(parents=True, exist_ok=True)
    session = make_session()
    total = len(repos)

    with psycopg.connect(DATABASE_URL) as conn:
        init_db(conn)

        for idx, full_name in enumerate(repos, start=1):
            if not args.force and repo_exists(conn, full_name):
                print(f"[{idx}/{total}] {full_name} — skipped (already in DB)")
                continue

            try:
                repo_id, rem_repo = ingest_repo(session, conn, full_name)
                commits_cnt, rem_c = ingest_commits(session, conn, repo_id, full_name)
                issues_cnt, rem_i = ingest_issues(session, conn, repo_id, full_name)
                remaining = rem_i or rem_c or rem_repo
                print(f"[{idx}/{total}] {full_name} — {commits_cnt} commits, {issues_cnt} issues/PRs | remaining={remaining}")
            except Exception as e:
                conn.rollback()
                msg = f"[{idx}/{total}] {full_name} — FAILED: {e}"
                print(msg)
                with FAILED_LOG.open("a", encoding="utf-8") as fl:
                    fl.write(f"{full_name}\t{e}\n")


if __name__ == "__main__":
    main()