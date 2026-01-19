from __future__ import annotations
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dateutil import parser as dtparser

from sentiment import score_sentiment_vader
from market_data import fetch_prices, compute_returns
from event_study import zscore_shocks, market_model_abnormal_returns
from regression import run_return_regression

def load_tweets(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df

def aggregate_sentiment(tweets: pd.DataFrame, freq: str = "1D") -> pd.DataFrame:
    # score
    scored = score_sentiment_vader(tweets, text_col="text")
    scored["date"] = scored["created_at"].dt.floor(freq)
    agg = (scored.groupby(["ticker", "date"])["sentiment_compound"]
           .mean()
           .reset_index()
           .rename(columns={"sentiment_compound":"sentiment"}))
    return agg

def plot_event_window(ev: pd.DataFrame, out_path: str):
    if ev.empty:
        return
    # Average CAR by day_offset
    g = ev.groupby("day_offset")["car"].mean().reset_index()
    plt.figure(figsize=(7,4))
    plt.plot(g["day_offset"], g["car"])
    plt.axvline(0)
    plt.xlabel("Days from event")
    plt.ylabel("Average CAR")
    plt.title("Average cumulative abnormal returns around sentiment shock")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tweets_csv", default="data/tweets.csv")
    ap.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT"])
    ap.add_argument("--market_ticker", default="^GSPC")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-01-01")
    ap.add_argument("--use_sample_data", action="store_true")
    args = ap.parse_args()

    tweets_path = "data/sample_tweets.csv" if args.use_sample_data else args.tweets_csv
    tweets = load_tweets(tweets_path)

    sent = aggregate_sentiment(tweets, freq="1D")
    sent = zscore_shocks(sent.rename(columns={"sentiment":"sentiment"}), group_col="ticker", value_col="sentiment", lookback=10, z=2.0)

    # Market data
    tickers = sorted(set(args.tickers))
    prices = fetch_prices(tickers + [args.market_ticker], start=args.start, end=args.end, interval="1d")
    rets = compute_returns(prices).dropna(subset=["ret"])

    stock = rets[rets["ticker"].isin(tickers)].merge(sent[["ticker","date","sentiment","zscore","shock"]], left_on=["ticker","date"], right_on=["ticker","date"], how="left")
    stock[["sentiment","zscore","shock"]] = stock[["sentiment","zscore","shock"]].fillna(0)

    market = rets[rets["ticker"] == args.market_ticker][["date","ret"]]

    ev = market_model_abnormal_returns(stock, market, estimation_window=30, event_window=3)
    ev.to_csv("reports/event_study_abnormal_returns.csv", index=False)

    # Summarize CAR at end of window
    if not ev.empty:
        summary = (ev.sort_values(["ticker","event_date","day_offset"])
                     .groupby(["ticker","event_date"], as_index=False)
                     .tail(1)[["ticker","event_date","car"]])
        summary.to_csv("reports/event_study_summary.csv", index=False)

    plot_event_window(ev, "reports/fig_event_window_returns.png")

    # Regression (daily returns)
    reg_text = run_return_regression(stock.rename(columns={"date":"date"}))
    with open("reports/regression_summary.txt", "w", encoding="utf-8") as f:
        f.write(reg_text)

    print("Done. See reports/ for outputs.")

if __name__ == "__main__":
    main()
