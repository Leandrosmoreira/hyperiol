"""Spread computation with hedge ratio modes."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_hedge_ratio_fixed(df: pd.DataFrame) -> pd.Series:
    """Full-sample OLS hedge ratio: log(CL) = alpha + beta * log(BRENT)."""
    y = np.log(df["price_cl"])
    x = np.log(df["price_brent"])

    # Remove NaN/inf
    valid = np.isfinite(y) & np.isfinite(x)
    if valid.sum() < 10:
        return pd.Series(np.nan, index=df.index, name="hedge_ratio")

    x_v, y_v = x[valid], y[valid]
    beta = np.cov(x_v, y_v)[0, 1] / np.var(x_v)

    return pd.Series(beta, index=df.index, name="hedge_ratio")


def compute_hedge_ratio_rolling(df: pd.DataFrame, window: int = 168) -> pd.Series:
    """Rolling OLS hedge ratio on log prices."""
    y = np.log(df["price_cl"])
    x = np.log(df["price_brent"])

    cov_xy = y.rolling(window).cov(x)
    var_x = x.rolling(window).var()

    beta = cov_xy / var_x
    beta.name = "hedge_ratio"
    return beta


def compute_spread(
    df: pd.DataFrame,
    mode: str = "log",
    hedge_mode: str = "rolling_ols",
    hedge_window: int = 168,
) -> pd.DataFrame:
    """Add hedge_ratio, spread_linear, spread_log columns to df.

    Args:
        df: DataFrame with price_cl and price_brent columns
        mode: "log" or "linear" — which spread feeds downstream z-score
        hedge_mode: "fixed_ols" or "rolling_ols"
        hedge_window: window for rolling OLS

    Returns:
        df with added columns: hedge_ratio, spread_linear, spread_log
    """
    if hedge_mode == "fixed_ols":
        df["hedge_ratio"] = compute_hedge_ratio_fixed(df)
    else:
        df["hedge_ratio"] = compute_hedge_ratio_rolling(df, window=hedge_window)

    beta = df["hedge_ratio"]

    df["spread_linear"] = df["price_cl"] - beta * df["price_brent"]
    df["spread_log"] = np.log(df["price_cl"]) - beta * np.log(df["price_brent"])

    return df
