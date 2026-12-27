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

-- 4. Continuous Weekly Metrics (for ARIMA / SARIMA & LSTM Autoencoder)
CREATE TABLE IF NOT EXISTS weekly_metrics (
    repo_id BIGINT NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    week_start DATE NOT NULL,
    commits_count INT NOT NULL DEFAULT 0,
    active_contributors INT NOT NULL DEFAULT 0,
    issues_opened INT NOT NULL DEFAULT 0,
    issues_closed INT NOT NULL DEFAULT 0,
    prs_opened INT NOT NULL DEFAULT 0,
    prs_closed INT NOT NULL DEFAULT 0,
    open_backlog_end INT NOT NULL DEFAULT 0,
    PRIMARY KEY (repo_id, week_start)
);

-- 5. Leakage-Free Cutoff Features & Labels (for XGBoost / Logistic Regression)
CREATE TABLE IF NOT EXISTS cutoff_features (
    repo_id BIGINT NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    full_name TEXT NOT NULL,
    cutoff_date DATE NOT NULL,
    commits_30d INT NOT NULL,
    commits_90d INT NOT NULL,
    commits_180d INT NOT NULL,
    contributors_30d INT NOT NULL,
    contributors_90d INT NOT NULL,
    contributors_180d INT NOT NULL,
    days_since_last_commit DOUBLE PRECISION NOT NULL,
    open_issues_at_cutoff INT NOT NULL,
    open_prs_at_cutoff INT NOT NULL,
    issues_opened_90d INT NOT NULL,
    issues_closed_90d INT NOT NULL,
    issue_close_ratio_90d DOUBLE PRECISION NOT NULL,
    commit_trend_ratio DOUBLE PRECISION NOT NULL,
    went_quiet INT NOT NULL CHECK (went_quiet IN (0, 1)),
    PRIMARY KEY (repo_id, cutoff_date)
);

-- Indexes for fast date-range queries in Step 4
CREATE INDEX IF NOT EXISTS idx_commits_repo_committed_at
    ON commits (repo_id, committed_at);

CREATE INDEX IF NOT EXISTS idx_issues_repo_created_at
    ON issues (repo_id, created_at);