-- 1. Repositories metadata
CREATE TABLE IF NOT EXISTS repos (
    id BIGINT PRIMARY KEY,
    full_name TEXT UNIQUE NOT NULL,
    created_at TIMESTAMPTZ,
    default_branch TEXT,
    is_fork BOOLEAN,
    archived BOOLEAN,
    stargazers_count INT,
    open_issues_count INT,
    pushed_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Commits (composite PK prevents duplicates across forks)
CREATE TABLE IF NOT EXISTS commits (
    repo_id BIGINT NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    sha TEXT NOT NULL,
    author_login TEXT,
    author_email TEXT,
    committed_at TIMESTAMPTZ NOT NULL,
    message TEXT,
    PRIMARY KEY (repo_id, sha)
);

-- 3. Issues & Pull Requests (composite PK matches #123 on GitHub)
CREATE TABLE IF NOT EXISTS issues (
    repo_id BIGINT NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    issue_number INT NOT NULL,
    is_pr BOOLEAN NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('open', 'closed')),
    author_login TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    closed_at TIMESTAMPTZ,
    comments_count INT,
    PRIMARY KEY (repo_id, issue_number)
);

-- Indexes for fast date-range queries in Step 4
CREATE INDEX IF NOT EXISTS idx_commits_repo_committed_at
    ON commits (repo_id, committed_at);

CREATE INDEX IF NOT EXISTS idx_issues_repo_created_at
    ON issues (repo_id, created_at);