"""Grid viability analysis per level."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hyperoil.config import Config


def compute_grid_viability(
    events: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """Compute viability table per grid level.

    Returns table with: level, entry_z, mae_mean, mae_p95,
    reversion_pct, bars_to_exit_mean, survival_pct
    """
    stop_z = cfg.grid.stop_z
    rows = []

    for lv in cfg.grid.levels:
        mask = events["grid_level"] == lv.label
        subset = events[mask]

        if len(subset) == 0:
            rows.append({
                "level": lv.label,
                "entry_z": lv.z,
                "count": 0,
                "mae_mean": np.nan,
                "mae_p95": np.nan,
                "reversion_pct": np.nan,
                "bars_to_exit_mean": np.nan,
                "bars_to_exit_median": np.nan,
                "survival_pct": np.nan,
                "survived_to_halflife_pct": np.nan,
            })
            continue

        # Reversion = had a bars_to_exit (eventually |z| < exit_z)
        reverted = subset["bars_to_exit"].notna()
        reversion_pct = reverted.mean()

        # Bars to exit (only for those that reverted)
        bte = subset.loc[reverted, "bars_to_exit"]
        bars_mean = bte.mean() if len(bte) > 0 else np.nan
        bars_median = bte.median() if len(bte) > 0 else np.nan

        # Survival: MAE didn't breach stop_z
        mae_vals = subset["mae"]
        entry_abs = subset["entry_zscore"].abs()
        # Stop is breached if entry_z + MAE >= stop_z
        breached = (entry_abs + mae_vals) >= stop_z
        survival_pct = (~breached).mean()

        # Survived to half-life
        sth = subset["survived_to_halflife"].dropna()
        survived_hl = sth.mean() if len(sth) > 0 else np.nan

        rows.append({
            "level": lv.label,
            "entry_z": lv.z,
            "count": len(subset),
            "mae_mean": mae_vals.mean(),
            "mae_p95": mae_vals.quantile(0.95) if len(mae_vals) > 0 else np.nan,
            "reversion_pct": reversion_pct,
            "bars_to_exit_mean": bars_mean,
            "bars_to_exit_median": bars_median,
            "survival_pct": survival_pct,
            "survived_to_halflife_pct": survived_hl,
        })

    return pd.DataFrame(rows)
