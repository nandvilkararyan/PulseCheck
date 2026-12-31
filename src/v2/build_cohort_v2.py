"""Build an unbiased, multi-tier, multi-language cohort (~1,200 repos) with zero outcome leakage.

Unlike v1 (which filtered by pushed: dates and stars:50..1000), v2 samples strictly by
creation window, primary language, and star tier — NEVER by future push/abandonment outcome.
"""

from __future__ import annotations

import csv
import os
import random
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

OUTPUT_CSV = Path("data/v2/cohort_v2.csv")
SEARCH_URL = "https://api.github.com/search/repositories"

LANGUAGES = ["Python", "JavaScript", "TypeScript", "Go", "Rust", "Java"]

STAR_TIERS: list[tuple[str, str]] = [
    ("micro", "10..49"),
    ("small", "50..499"),
    ("medium", "500..4999"),
    ("large", "5000..500000"),
]

# Pre-study creation windows (independent of 2025-2026 maintenance outcomes)
CREATED_WINDOWS = [
    ("2019-01-01..2021-12-31", 25),
    ("2022-01-01..2023-12-31", 25),
]


def search_repos(session: requests.Session, query: str, per_page: int = 30) -> list[dict]:
    for attempt in range(4):
        resp = session.get(
            SEARCH_URL,
            params={
                "q": query,
                "sort": "created",
                "order": "desc",
                "per_page": min(100, per_page),
                "page": 1,
            },
            timeout=25,
        )
        if resp.status_code in {403, 429}:
            reset_ts = resp.headers.get("X-RateLimit-Reset")
            wait_s = max(5, int(reset_ts) - int(time.time()) + 2) if reset_ts else 20
            wait_s = min(wait_s, 75)
            print(f"[search-limit] HTTP {resp.status_code}, sleeping {wait_s}s...")
            time.sleep(wait_s)
            continue
        if resp.status_code >= 500:
            time.sleep(2 ** (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json().get("items") or []
    return []


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    token = os.getenv("GITHUB_TOKEN")
    session = requests.Session()
    session.headers.update({
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}" if token else "",
    })

    seen: set[str] = set()
    rows: list[dict[str, str | int]] = []

    for lang in LANGUAGES:
        for tier_name, star_range in STAR_TIERS:
            tier_count = 0
            for created_range, target in CREATED_WINDOWS:
                query = f"language:{lang} stars:{star_range} created:{created_range} fork:false"
                items = search_repos(session, query, per_page=max(30, target + 10))
                # Respect GitHub Search API 30 req/min limit
                time.sleep(2.2)

                added = 0
                for item in items:
                    fn = item.get("full_name")
                    if not fn or fn.lower() in seen:
                        continue
                    seen.add(fn.lower())
                    rows.append({
                        "full_name": fn,
                        "language_stratum": lang,
                        "star_tier": tier_name,
                        "stars_search": int(item.get("stargazers_count") or 0),
                        "created_window": created_range,
                    })
                    added += 1
                    tier_count += 1
                    if added >= target:
                        break
            print(f"  {lang:11s} | {tier_name:7s} ({star_range:12s}) -> {tier_count} repos")

    rng = random.Random(42)
    rng.shuffle(rows)

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["full_name", "language_stratum", "star_tier", "stars_search", "created_window"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} unique repos to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
