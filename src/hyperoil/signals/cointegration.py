"""Rolling cointegration tests (ADF on spread)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def _adf_pvalue(series: pd.Series) -> float:
    """Run ADF test, return p-value. Returns NaN on failure."""
    try:
        clean = series.dropna()
        if len(clean) < 20:
            return np.nan
        result = adfuller(clean, maxlag=1, regression="c", autolag=None)
        return result[1]  # p-value
    except Exception:
        return np.nan


def compute_cointegration(
    df: pd.DataFrame,
    spread_col: str = "spread_log",
    window: int = 720,
    step: int = 24,
    p_threshold: float = 0.05,
) -> pd.DataFrame:
    """Add rolling ADF p-value and cointegration flag.

    ADF is expensive, so we compute it every `step` bars and forward-fill.

    Args:
        df: DataFrame with spread column
        spread_col: column to test
        window: rolling window for ADF test
        step: compute ADF every N bars (forward-fill between)
        p_threshold: p-value threshold for cointegration

    Returns:
        df with: adf_pvalue, is_cointegrated
    """
    n = len(df)
    pvalues = pd.Series(np.nan, index=df.index)

    for i in range(window, n, step):
        segment = df[spread_col].iloc[i - window : i]
        pvalues.iloc[i] = _adf_pvalue(segment)

    # Forward-fill between steps
    pvalues = pvalues.ffill()

    df["adf_pvalue"] = pvalues
    df["is_cointegrated"] = pvalues < p_threshold

    return df
