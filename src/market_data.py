from __future__ import annotations
import pandas as pd
import yfinance as yf

def fetch_prices(tickers: list[str], start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    """Fetch adjusted close prices via yfinance and return long-form dataframe."""
    data = yf.download(tickers=tickers, start=start, end=end, interval=interval, auto_adjust=True, progress=False, group_by="ticker")
    # Normalize to long
    frames = []
    if isinstance(tickers, str):
        tickers = [tickers]
    for t in tickers:
        if (t, "Close") in data.columns:
            s = data[(t, "Close")].rename("price")
        elif "Close" in data.columns:  # single ticker case
            s = data["Close"].rename("price")
        else:
            continue
        tmp = s.reset_index().rename(columns={"Date": "date"})
        tmp["ticker"] = t
        frames.append(tmp)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.sort_values(["ticker", "date"]).copy()
    prices["ret"] = prices.groupby("ticker")["price"].pct_change()
    return prices
