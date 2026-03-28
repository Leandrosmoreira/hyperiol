"""Price normalization, alignment, and returns calculation."""

from __future__ import annotations

import pandas as pd
import numpy as np


def load_and_align(df_left: pd.DataFrame, df_right: pd.DataFrame) -> pd.DataFrame:
    """Align two candle DataFrames by timestamp via inner join.

    Expects columns: timestamp, open, high, low, close, volume
    Returns DataFrame with: timestamp, price_cl, price_brent, ret_cl, ret_brent
    """
    left = df_left[["timestamp", "close"]].rename(columns={"close": "price_cl"})
    right = df_right[["timestamp", "close"]].rename(columns={"close": "price_brent"})

    df = pd.merge(left, right, on="timestamp", how="inner").sort_values("timestamp").reset_index(drop=True)

    df["ret_cl"] = np.log(df["price_cl"] / df["price_cl"].shift(1))
    df["ret_brent"] = np.log(df["price_brent"] / df["price_brent"].shift(1))

    return df
