"""Optional utility: fetch recent tweets via X API (if you have access).

This script is intentionally minimal because API tiers/limits change.
If you use it, set X_BEARER_TOKEN in your environment and adjust the query.

Example:
python src/fetch_tweets_x_api.py --query "(AAPL OR Apple) lang:en -is:retweet" --max_pages 5 --out data/tweets.csv
"""

from __future__ import annotations
import os, argparse, time
import pandas as pd
import requests
from dateutil import parser as dtparser

from .config import X_BEARER_TOKEN

API_URL = "https://api.x.com/2/tweets/search/recent"

def fetch_page(query: str, next_token: str | None = None, max_results: int = 100):
    headers = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}
    params = {
        "query": query,
        "max_results": max_results,
        "tweet.fields": "created_at,lang",
    }
    if next_token:
        params["next_token"] = next_token
    r = requests.get(API_URL, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--max_pages", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--out", default="data/tweets.csv")
    ap.add_argument("--ticker", default="AAPL", help="Ticker label stored in output")
    args = ap.parse_args()

    if not X_BEARER_TOKEN:
        raise SystemExit("Missing X_BEARER_TOKEN env var.")

    rows = []
    token = None
    for _ in range(args.max_pages):
        js = fetch_page(args.query, next_token=token)
        for t in js.get("data", []):
            rows.append({
                "created_at": t.get("created_at"),
                "ticker": args.ticker,
                "text": t.get("text", ""),
            })
        token = js.get("meta", {}).get("next_token")
        if not token:
            break
        time.sleep(args.sleep)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")

if __name__ == "__main__":
    main()
