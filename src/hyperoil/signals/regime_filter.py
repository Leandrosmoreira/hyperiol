"""Regime classification and filtering — rules-based, zero LLM."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _compute_trend_slope(
    df: pd.DataFrame,
    spread_col: str = "spread_log",
    window: int = 48,
) -> pd.Series:
    """Rolling linear regression slope of spread — detects trending behavior."""
    spread = df[spread_col]
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_var = np.sum((x - x_mean) ** 2)

    def _slope(chunk):
        if len(chunk) < window or chunk.isna().any():
            return np.nan
        y = chunk.values
        return np.sum((x - x_mean) * (y - y.mean())) / x_var

    return spread.rolling(window).apply(_slope, raw=False)


def compute_regime(
    df: pd.DataFrame,
    min_correlation: float = 0.70,
    max_vol_regime: str = "high",
    max_trend_slope: float = 0.01,
    spread_col: str = "spread_log",
) -> pd.DataFrame:
    """Classify each bar into GOOD / CAUTION / BAD regime.

    Rules:
        GOOD:   low/normal vol AND corr >= min_corr AND no trend
        CAUTION: normal/high vol AND corr 0.50-0.70 AND slight trend
        BAD:    high/extreme vol AND corr < 0.50 AND/OR strong trend

    Also computes regime_valid = True only for GOOD.

    Args:
        df: DataFrame with vol_regime, correlation_returns, spread_log
        min_correlation: minimum correlation for GOOD regime
        max_vol_regime: block regimes above this ("high" blocks "extreme")
        max_trend_slope: max abs slope for no-trend classification

    Returns:
        df with: spread_slope, regime_label, regime_valid
    """
    vol_blocked = {"extreme"} if max_vol_regime == "high" else {"high", "extreme"}

    df["spread_slope"] = _compute_trend_slope(df, spread_col)

    conditions_bad = (
        (df["vol_regime"].isin(vol_blocked))
        | (df["correlation_returns"] < 0.50)
        | (df["spread_slope"].abs() > max_trend_slope * 2)
    )

    conditions_good = (
        (~df["vol_regime"].isin(vol_blocked))
        & (df["correlation_returns"] >= min_correlation)
        & (df["spread_slope"].abs() <= max_trend_slope)
    )

    df["regime_label"] = np.where(
        conditions_bad, "BAD",
        np.where(conditions_good, "GOOD", "CAUTION")
    )
    df["regime_valid"] = df["regime_label"] == "GOOD"

    return df
