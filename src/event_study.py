from __future__ import annotations
import pandas as pd
import numpy as np
import statsmodels.api as sm

def zscore_shocks(signal: pd.DataFrame, group_col: str, value_col: str, lookback: int = 10, z: float = 2.0) -> pd.DataFrame:
    """Flag sentiment shocks as |z-score| >= z using trailing lookback periods."""
    df = signal.sort_values([group_col, "date"]).copy()

    def _calc(g: pd.DataFrame) -> pd.DataFrame:
        x = g[value_col]
        m = x.rolling(lookback, min_periods=max(3, lookback//2)).mean()
        s = x.rolling(lookback, min_periods=max(3, lookback//2)).std(ddof=0)
        zscore = (x - m) / s.replace(0, np.nan)
        g["zscore"] = zscore
        g["shock"] = (zscore.abs() >= z).astype(int)
        return g

    return df.groupby(group_col, group_keys=False).apply(_calc)

def market_model_abnormal_returns(stock: pd.DataFrame, market: pd.DataFrame,
                                  estimation_window: int = 30,
                                  event_window: int = 3) -> pd.DataFrame:
    """Compute abnormal returns around each shock date using a market model.
    Assumes inputs contain columns: ticker, date, ret, shock (for stock); date, ret (for market).
    """
    stock = stock.sort_values(["ticker", "date"]).copy()
    market = market.sort_values("date").copy()

    merged = stock.merge(market[["date", "ret"]].rename(columns={"ret":"mkt_ret"}), on="date", how="left")

    rows = []
    for t, g in merged.groupby("ticker"):
        g = g.dropna(subset=["ret", "mkt_ret"]).reset_index(drop=True)
        shock_dates = g.loc[g["shock"] == 1, "date"].tolist()

        for sd in shock_dates:
            idx = g.index[g["date"] == sd]
            if len(idx) == 0:
                continue
            i = int(idx[0])

            est_start = max(0, i - estimation_window - event_window)
            est_end = max(0, i - event_window)  # exclusive
            if est_end - est_start < max(15, estimation_window//2):
                continue

            est = g.iloc[est_start:est_end]
            X = sm.add_constant(est["mkt_ret"])
            y = est["ret"]
            model = sm.OLS(y, X, missing="drop").fit()

            ev_start = max(0, i - event_window)
            ev_end = min(len(g), i + event_window + 1)
            ev = g.iloc[ev_start:ev_end].copy()
            ev["expected_ret"] = model.predict(sm.add_constant(ev["mkt_ret"]))
            ev["abnormal_ret"] = ev["ret"] - ev["expected_ret"]
            ev["car"] = ev["abnormal_ret"].cumsum()

            for _, r in ev.iterrows():
                rows.append({
                    "ticker": t,
                    "event_date": sd,
                    "date": r["date"],
                    "ret": float(r["ret"]),
                    "mkt_ret": float(r["mkt_ret"]),
                    "abnormal_ret": float(r["abnormal_ret"]),
                    "car": float(r["car"]),
                    "day_offset": int((r["date"] - sd).days),
                })

    return pd.DataFrame(rows)
