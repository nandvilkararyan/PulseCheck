import os
import requests
import psycopg
from dotenv import load_dotenv

# Loads variables from .env in the project root
load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
DATABASE_URL = os.getenv("DATABASE_URL")

print("--- GitHub API Check ---")
headers = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
}
response = requests.get("https://api.github.com/repos/tiangolo/fastapi", headers=headers)
print(f"HTTP Status: {response.status_code}")

if response.status_code == 200:
    data = response.json()
    print(f"Repo: {data['full_name']}")
    print(f"Stars: {data['stargazers_count']}")
    print(f"Rate Limit: {response.headers.get('X-RateLimit-Limit')}")
    print(f"Rate Remaining: {response.headers.get('X-RateLimit-Remaining')}")
else:
    print(f"Error: {response.text}")

print("\n--- PostgreSQL Check ---")
with psycopg.connect(DATABASE_URL) as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT 1;")
        print(f"SELECT 1 result: {cur.fetchone()[0]}")