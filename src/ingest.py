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
TARGET_REPO = "encode/httpx"  # Smaller, fast repo for testing


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    })
    return session


def github_get(session: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    resp = session.get(url, params=params, timeout=30)

    # Rate-limit guard
    remaining = resp.headers.get("X-RateLimit-Remaining")
    reset_ts = resp.headers.get("X-RateLimit-Reset")
    if remaining is not None and int(remaining) < 10 and reset_ts is not None:
        sleep_seconds = max(0, int(reset_ts) - int(time.time())) + 5
        print(f"[rate-limit] Remaining={remaining}. Sleeping {sleep_seconds}s until reset...")
        time.sleep(sleep_seconds)

    # Empty repo quirk on /commits
    if resp.status_code == 409 and "/commits" in url:
        return resp

    resp.raise_for_status()
    return resp


def init_db(conn: psycopg.Connection) -> None:
    schema_path = Path(__file__).parent / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    print("Schema applied successfully.")


def ingest_repo(session: requests.Session, conn: psycopg.Connection, full_name: str) -> int:
    url = f"https://api.github.com/repos/{full_name}"
    data = github_get(session, url).json()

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
    print(f"Upserted repo: {data['full_name']} (id={data['id']})")
    return data["id"]


def ingest_commits(session: requests.Session, conn: psycopg.Connection, repo_id: int, full_name: str) -> None:
    url: str | None = f"https://api.github.com/repos/{full_name}/commits"
    params: dict | None = {"since": SINCE, "per_page": 100}
    total_fetched = 0

    with conn.cursor() as cur:
        while url is not None:
            resp = github_get(session, url, params=params)
            if resp.status_code == 409:
                print("Repository is empty (0 commits).")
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
            params = None  # next URL already includes query params

    print(f"Fetched {total_fetched} commits.")


def ingest_issues(session: requests.Session, conn: psycopg.Connection, repo_id: int, full_name: str) -> None:
    url: str | None = f"https://api.github.com/repos/{full_name}/issues"
    params: dict | None = {"state": "all", "since": SINCE, "per_page": 100}
    total_fetched = 0

    with conn.cursor() as cur:
        while url is not None:
            resp = github_get(session, url, params=params)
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

    print(f"Fetched {total_fetched} issues/PRs.")


def print_counts(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM repos;")
        repos_cnt = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM commits;")
        commits_cnt = cur.fetchone()[0]

        cur.execute("SELECT is_pr, state, COUNT(*) FROM issues GROUP BY is_pr, state ORDER BY is_pr, state;")
        issues_breakdown = cur.fetchall()

    print("\n--- Current DB Row Counts ---")
    print(f"repos:   {repos_cnt}")
    print(f"commits: {commits_cnt}")
    print("issues breakdown (is_pr, state, count):")
    for row in issues_breakdown:
        print(f"  {row}")


def main() -> None:
    session = make_session()
    with psycopg.connect(DATABASE_URL) as conn:
        init_db(conn)
        repo_id = ingest_repo(session, conn, TARGET_REPO)
        ingest_commits(session, conn, repo_id, TARGET_REPO)
        ingest_issues(session, conn, repo_id, TARGET_REPO)
        print_counts(conn)


if __name__ == "__main__":
    main()