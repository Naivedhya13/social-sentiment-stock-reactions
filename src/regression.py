from __future__ import annotations
import pandas as pd
import statsmodels.api as sm

def run_return_regression(df: pd.DataFrame) -> str:
    """OLS: ret ~ shock_zscore + lag_ret + (optional) sentiment level; robust SE."""
    d = df.sort_values(["ticker", "date"]).copy()
    d["lag_ret"] = d.groupby("ticker")["ret"].shift(1)
    d = d.dropna(subset=["ret", "zscore", "lag_ret"])

    X = d[["zscore", "lag_ret"]]
    X = sm.add_constant(X)
    y = d["ret"]

    model = sm.OLS(y, X, missing="drop").fit(cov_type="HC3")
    return model.summary().as_text()
