"""Rolling correlation of prices and returns."""

from __future__ import annotations

import pandas as pd


def compute_correlation(
    df: pd.DataFrame,
    window: int = 168,
) -> pd.DataFrame:
    """Add rolling correlation columns.

    Args:
        df: DataFrame with price_cl, price_brent, ret_cl, ret_brent
        window: rolling window

    Returns:
        df with: correlation_prices, correlation_returns
    """
    df["correlation_prices"] = (
        df["price_cl"].rolling(window).corr(df["price_brent"])
    )
    df["correlation_returns"] = (
        df["ret_cl"].rolling(window).corr(df["ret_brent"])
    )

    return df
