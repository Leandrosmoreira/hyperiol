"""Volatility computation and regime classification."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_realized_vol(series: pd.Series, window: int = 24) -> pd.Series:
    """Annualized realized volatility from log returns."""
    return series.rolling(window).std() * np.sqrt(365 * 24 / window)


def compute_volatility(
    df: pd.DataFrame,
    window: int = 24,
    regime_thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Add volatility columns and regime classification.

    Args:
        df: DataFrame with ret_cl, ret_brent, spread_log columns
        window: rolling window for vol calculation
        regime_thresholds: quantile thresholds for regime classification
            {"low": 0.25, "normal": 0.50, "high": 0.75}

    Returns:
        df with: vol_cl, vol_brent, vol_spread, vol_regime
    """
    if regime_thresholds is None:
        regime_thresholds = {"low": 0.25, "normal": 0.50, "high": 0.75}

    df["vol_cl"] = compute_realized_vol(df["ret_cl"], window)
    df["vol_brent"] = compute_realized_vol(df["ret_brent"], window)

    # Spread returns (diff of spread)
    spread_ret = df["spread_log"].diff()
    df["vol_spread"] = spread_ret.rolling(window).std() * np.sqrt(365 * 24 / window)

    # Classify regime based on vol_spread quantiles
    vol = df["vol_spread"].dropna()
    if len(vol) > 0:
        q_low = vol.quantile(regime_thresholds["low"])
        q_normal = vol.quantile(regime_thresholds["normal"])
        q_high = vol.quantile(regime_thresholds["high"])

        conditions = [
            df["vol_spread"] <= q_low,
            df["vol_spread"] <= q_normal,
            df["vol_spread"] <= q_high,
        ]
        choices = ["low", "normal", "high"]
        df["vol_regime"] = np.select(conditions, choices, default="extreme")
    else:
        df["vol_regime"] = np.nan

    return df
