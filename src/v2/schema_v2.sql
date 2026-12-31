-- PulseCheck v2 expanded relational schema (SQLite-compatible, mirrors PostgreSQL)
-- Stores multi-tier, multi-language cohort data with bot flags, PR merges, and releases.

CREATE TABLE IF NOT EXISTS repos_v2 (
    repo_id INTEGER PRIMARY KEY,
    full_name TEXT UNIQUE NOT NULL,
    primary_language TEXT,
    star_tier TEXT NOT NULL,
    stars_at_ingest INTEGER NOT NULL,
    forks_count INTEGER NOT NULL DEFAULT 0,
    is_fork INTEGER NOT NULL DEFAULT 0,
    is_archived INTEGER NOT NULL DEFAULT 0,
    created_at TEXT,
    pushed_at TEXT,
    default_branch TEXT,
    open_issues_total INTEGER NOT NULL DEFAULT 0,
    closed_issues_total INTEGER NOT NULL DEFAULT 0,
    open_prs_total INTEGER NOT NULL DEFAULT 0,
    merged_prs_total INTEGER NOT NULL DEFAULT 0,
    closed_prs_total INTEGER NOT NULL DEFAULT 0,
    releases_total INTEGER NOT NULL DEFAULT 0,
    history_complete INTEGER NOT NULL DEFAULT 1,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS commits_v2 (
    repo_id INTEGER NOT NULL,
    oid TEXT NOT NULL,
    author_key TEXT,
    author_login TEXT,
    author_email TEXT,
    is_bot INTEGER NOT NULL DEFAULT 0,
    committed_at TEXT NOT NULL,
    headline TEXT,
    PRIMARY KEY (repo_id, oid),
    FOREIGN KEY (repo_id) REFERENCES repos_v2(repo_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_commits_v2_repo_date
    ON commits_v2 (repo_id, committed_at);

CREATE TABLE IF NOT EXISTS issues_v2 (
    repo_id INTEGER NOT NULL,
    number INTEGER NOT NULL,
    state TEXT NOT NULL,
    author_login TEXT,
    is_bot INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    closed_at TEXT,
    first_response_at TEXT,
    PRIMARY KEY (repo_id, number),
    FOREIGN KEY (repo_id) REFERENCES repos_v2(repo_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_issues_v2_repo_created
    ON issues_v2 (repo_id, created_at);

CREATE TABLE IF NOT EXISTS prs_v2 (
    repo_id INTEGER NOT NULL,
    number INTEGER NOT NULL,
    state TEXT NOT NULL,
    author_login TEXT,
    is_bot INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    merged_at TEXT,
    closed_at TEXT,
    PRIMARY KEY (repo_id, number),
    FOREIGN KEY (repo_id) REFERENCES repos_v2(repo_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_prs_v2_repo_created
    ON prs_v2 (repo_id, created_at);

CREATE TABLE IF NOT EXISTS releases_v2 (
    repo_id INTEGER NOT NULL,
    tag_name TEXT NOT NULL,
    published_at TEXT NOT NULL,
    PRIMARY KEY (repo_id, tag_name),
    FOREIGN KEY (repo_id) REFERENCES repos_v2(repo_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_releases_v2_repo_pub
    ON releases_v2 (repo_id, published_at);
