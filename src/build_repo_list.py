import csv
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
OUTPUT_PATH = Path("data/repos_list.csv")

BUCKETS = [
    ("lively", "stars:50..1000 fork:false created:<2024-06-01 language:python pushed:>2026-10-01", 80),
    ("older_quiet", "stars:50..1000 fork:false created:<2024-06-01 language:python pushed:2024-10-01..2025-12-31", 60),
    ("mid_window", "stars:50..1000 fork:false created:<2024-06-01 language:python pushed:2026-04-01..2026-09-30", 60),
]


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    }

    seen: set[str] = set()
    rows: list[tuple[str, str]] = []

    for bucket_name, query, target in BUCKETS:
        url = "https://api.github.com/search/repositories"
        params = {
            "q": query,
            "sort": "updated",
            "order": "desc",
            "per_page": min(100, target + 20),  # small buffer for deduplication/skips
        }
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        items = resp.json().get("items", [])

        added = 0
        for item in items:
            if added >= target:
                break
            full_name = item["full_name"]
            if full_name in seen:
                continue
            # Skip repos already archived before 2024 if any slipped through
            if item.get("archived") and item.get("pushed_at", "") < "2024-01-01":
                continue

            seen.add(full_name)
            rows.append((full_name, bucket_name))
            added += 1

        print(f"Bucket '{bucket_name}': added {added}/{target} repos")
        time.sleep(2)  # stay comfortably under 30 search req/min

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["full_name", "bucket"])
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} unique repos to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()