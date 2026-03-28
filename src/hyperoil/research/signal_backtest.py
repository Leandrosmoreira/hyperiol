"""Forward-looking signal event analysis — no trade simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hyperoil.config import Config


def compute_signal_events(
    df: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """For each bar where |z-score| >= entry threshold, look forward and measure:
    - bars_to_mean: bars until z crosses 0
    - bars_to_exit: bars until |z| < exit_z
    - mae: max adverse z-score excursion
    - mfe: max favorable z-score excursion
    - survived_to_halflife: MAE didn't breach stop before half-life
    - pnl_zscore at fixed horizons

    Returns DataFrame of signal events.
    """
    z = df["zscore"].values
    timestamps = df["timestamp"].values
    n = len(z)
    entry_z = cfg.grid.entry_z
    exit_z = cfg.grid.exit_z
    stop_z = cfg.grid.stop_z
    levels = cfg.grid.levels

    events = []

    for i in range(n):
        zi = z[i]
        abs_zi = abs(zi)

        if abs_zi < entry_z or np.isnan(zi):
            continue

        # Direction
        direction = "short_spread" if zi > 0 else "long_spread"
        sign = 1.0 if zi > 0 else -1.0  # favorable = z moving toward 0

        # Grid level
        grid_level = None
        for lv in reversed(levels):
            if abs_zi >= lv.z:
                grid_level = lv.label
                break

        # Regime at entry
        regime_valid = bool(df.iloc[i].get("regime_valid", False))
        regime_label = str(df.iloc[i].get("regime_label", ""))

        # Half-life at entry
        halflife_at_entry = df.iloc[i].get("halflife", np.nan)

        # Forward analysis
        bars_to_mean = None
        bars_to_exit = None
        mae = 0.0  # max adverse excursion (z moving further from 0)
        mfe = 0.0  # max favorable excursion (z moving toward 0)
        survived = True

        for j in range(i + 1, n):
            zj = z[j]
            if np.isnan(zj):
                continue

            # Z-score change in the favorable direction
            # For short_spread (entered at z>0): favorable = z decreasing
            # For long_spread (entered at z<0): favorable = z increasing
            delta = (zi - zj) * sign  # positive = favorable

            # Adverse excursion: how much further z went against us
            adverse = (abs(zj) - abs_zi)
            if adverse > mae:
                mae = adverse

            # Favorable excursion: how much z came back toward 0
            favorable = (abs_zi - abs(zj))
            if favorable > mfe:
                mfe = favorable

            # Check stop
            if abs(zj) >= stop_z:
                survived = False

            # Bars to mean (z crosses 0)
            if bars_to_mean is None and zj * zi <= 0:
                bars_to_mean = j - i

            # Bars to exit (|z| < exit_z)
            if bars_to_exit is None and abs(zj) < exit_z:
                bars_to_exit = j - i

            # If both found, no need to continue (but we still track MAE/MFE)
            if bars_to_mean is not None and bars_to_exit is not None:
                # Continue to track MAE/MFE until end or until it reverts
                if abs(zj) < exit_z:
                    break

        # Survived to half-life check
        survived_to_halflife = None
        if not np.isnan(halflife_at_entry) and halflife_at_entry > 0:
            hl_bars = int(halflife_at_entry)
            end_idx = min(i + hl_bars, n)
            hl_segment = z[i + 1 : end_idx]
            if len(hl_segment) > 0:
                max_adverse_in_hl = np.nanmax(np.abs(hl_segment)) if len(hl_segment) > 0 else 0
                survived_to_halflife = max_adverse_in_hl < stop_z

        # PnL z-score at fixed horizons
        pnl = {}
        for h in [6, 12, 24, 48, 72]:
            idx = i + h
            if idx < n and not np.isnan(z[idx]):
                # PnL = favorable z-score change
                pnl[f"pnl_zscore_{h}"] = (zi - z[idx]) * sign
            else:
                pnl[f"pnl_zscore_{h}"] = np.nan

        events.append({
            "timestamp": int(timestamps[i]),
            "interval": cfg.data.interval,
            "direction": direction,
            "entry_zscore": zi,
            "grid_level": grid_level,
            "regime_valid": regime_valid,
            "regime_label": regime_label,
            "bars_to_mean": bars_to_mean,
            "bars_to_exit": bars_to_exit,
            "mae": mae,
            "mfe": mfe,
            "survived_to_halflife": survived_to_halflife,
            **pnl,
        })

    return pd.DataFrame(events)
