"""Z-score computation with rolling statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_zscore(
    df: pd.DataFrame,
    spread_col: str = "spread_log",
    window: int = 168,
    min_std: float = 0.0001,
) -> pd.DataFrame:
    """Add z-score columns to df.

    Args:
        df: DataFrame with a spread column
        spread_col: which spread column to compute z-score on
        window: rolling window for mean/std
        min_std: minimum std to avoid division by near-zero

    Returns:
        df with added columns: zscore_mean, zscore_std, zscore
    """
    spread = df[spread_col]

    df["zscore_mean"] = spread.rolling(window).mean()
    df["zscore_std"] = spread.rolling(window).std()

    # Guard against near-zero std
    safe_std = df["zscore_std"].clip(lower=min_std)

    df["zscore"] = (spread - df["zscore_mean"]) / safe_std

    return df
