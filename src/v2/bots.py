"""Bot detection helpers shared by offline v2 ingestion/features and live API serving."""

from __future__ import annotations

import re

KNOWN_BOT_LOGINS = frozenset(
    {
        "dependabot",
        "dependabot-preview",
        "dependabot-bot",
        "renovate",
        "renovate-bot",
        "github-actions",
        "pre-commit-ci",
        "greenkeeper",
        "snyk-bot",
        "allcontributors",
        "mergify",
        "codecov",
        "coveralls",
        "bors",
        "kodiakhq",
        "depfu",
        "imgbot",
        "pyup-bot",
        "release-please",
        "semantic-release-bot",
        "lgtm-com",
        "stale",
        "netlify",
        "vercel",
        "sonarcloud",
        "coderabbitai",
        "sweep-ai",
        "gpt-engineer-app",
    }
)

BOT_LOGIN_RE = re.compile(r"(\[bot\]$|-bot$|^bot-)", re.IGNORECASE)
BOT_EMAIL_RE = re.compile(
    r"(dependabot|renovate|github-actions|pre-commit-ci|greenkeeper|snyk-bot|"
    r"allcontributors|\[bot\]@|noreply\+bot|49699333\+dependabot|"
    r"29139614\+renovate|41898282\+github-actions|66853113\+pre-commit-ci|"
    r"27856297\+dependabot-bot)",
    re.IGNORECASE,
)


def is_bot_author(
    login: str | None = None,
    email: str | None = None,
    typename: str | None = None,
) -> bool:
    """Return True if the commit/PR/issue author appears to be an automated bot."""
    if typename and typename.lower() == "bot":
        return True

    if login:
        norm = login.strip().lower()
        base = norm.removesuffix("[bot]")
        if base in KNOWN_BOT_LOGINS or BOT_LOGIN_RE.search(norm):
            return True

    if email and BOT_EMAIL_RE.search(email):
        return True

    return False


def contributor_key(
    login: str | None = None,
    email: str | None = None,
) -> str | None:
    """Canonical contributor identifier matching v1 COALESCE(NULLIF(login,''), email)."""
    if login and login.strip():
        return login.strip().lower()
    if email and email.strip():
        return email.strip().lower()
    return None
