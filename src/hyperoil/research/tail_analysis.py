"""Tail risk analysis: MAE distributions, z-score transitions, tail ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hyperoil.config import Config


def compute_mae_distribution(events: pd.DataFrame, levels: list) -> pd.DataFrame:
    """MAE distribution by grid level.

    Returns table with: level, entry_z, mae_mean, mae_median, mae_p75,
    mae_p90, mae_p95, mae_p99, mae_worst, count
    """
    rows = []
    for lv in levels:
        mask = events["grid_level"] == lv.label
        subset = events[mask]["mae"]

        if len(subset) == 0:
            continue

        rows.append({
            "level": lv.label,
            "entry_z": lv.z,
            "count": len(subset),
            "mae_mean": subset.mean(),
            "mae_median": subset.median(),
            "mae_p75": subset.quantile(0.75),
            "mae_p90": subset.quantile(0.90),
            "mae_p95": subset.quantile(0.95),
            "mae_p99": subset.quantile(0.99),
            "mae_worst": subset.max(),
        })

    return pd.DataFrame(rows)


def compute_z_transitions(
    df: pd.DataFrame,
    zscore_col: str = "zscore",
    entry_levels: list[float] | None = None,
    target_levels: list[float] | None = None,
) -> pd.DataFrame:
    """Compute % of times z-score transitions from entry level to higher target levels.

    E.g., given entry at z=2.0, what % of times did z reach 3.0, 4.0, 5.0?

    Returns table: entry_z, target_z, transition_pct, count
    """
    if entry_levels is None:
        entry_levels = [1.5, 2.0, 2.5, 3.0]
    if target_levels is None:
        target_levels = [3.0, 4.0, 5.0]

    z = df[zscore_col].values
    n = len(z)
    rows = []

    for entry_z in entry_levels:
        for target_z in target_levels:
            if target_z <= entry_z:
                continue

            crossings = 0
            reached_target = 0

            for i in range(n):
                abs_z = abs(z[i])
                if abs_z < entry_z or np.isnan(z[i]):
                    continue

                # Check if previously below entry (fresh crossing)
                if i > 0 and abs(z[i - 1]) >= entry_z:
                    continue

                crossings += 1

                # Look forward
                for j in range(i + 1, n):
                    if np.isnan(z[j]):
                        continue
                    if abs(z[j]) >= target_z:
                        reached_target += 1
                        break
                    if abs(z[j]) < entry_z * 0.5:
                        break  # reverted

            pct = reached_target / crossings if crossings > 0 else np.nan
            rows.append({
                "entry_z": entry_z,
                "target_z": target_z,
                "transition_pct": pct,
                "crossings": crossings,
                "reached_target": reached_target,
            })

    return pd.DataFrame(rows)


def compute_tail_ratio(events: pd.DataFrame, horizon: int = 24) -> float:
    """Tail ratio: mean gain of positive outcomes / abs(p99 loss).

    Uses pnl_zscore at given horizon.
    """
    col = f"pnl_zscore_{horizon}"
    if col not in events.columns:
        return np.nan

    pnl = events[col].dropna()
    if len(pnl) == 0:
        return np.nan

    gains = pnl[pnl > 0]
    mean_gain = gains.mean() if len(gains) > 0 else 0.0

    p99_loss = abs(pnl.quantile(0.01))  # 1st percentile = worst losses
    if p99_loss < 0.001:
        return np.nan

    return mean_gain / p99_loss


def compute_extreme_persistence(
    df: pd.DataFrame,
    zscore_col: str = "zscore",
    threshold: float = 3.0,
) -> dict:
    """How long does z-score stay above threshold once it gets there?

    Returns: {max_consecutive, mean_consecutive, count_episodes}
    """
    z = df[zscore_col].abs().values
    above = z >= threshold

    episodes = []
    current = 0
    for val in above:
        if val:
            current += 1
        else:
            if current > 0:
                episodes.append(current)
            current = 0
    if current > 0:
        episodes.append(current)

    if not episodes:
        return {"max_consecutive": 0, "mean_consecutive": 0, "count_episodes": 0}

    return {
        "max_consecutive": max(episodes),
        "mean_consecutive": np.mean(episodes),
        "count_episodes": len(episodes),
    }


def run_tail_analysis(
    df: pd.DataFrame,
    events: pd.DataFrame,
    cfg: Config,
) -> dict:
    """Run complete tail analysis. Returns dict with all results."""
    results = {}

    # MAE distribution by level
    results["mae_distribution"] = compute_mae_distribution(events, cfg.grid.levels)

    # Z-score transitions
    entry_levels = [lv.z for lv in cfg.grid.levels]
    results["z_transitions"] = compute_z_transitions(
        df, entry_levels=entry_levels, target_levels=[3.0, 3.5, 4.0, 4.5, 5.0]
    )

    # Tail ratio at multiple horizons
    results["tail_ratios"] = {
        h: compute_tail_ratio(events, h) for h in [6, 12, 24, 48, 72]
    }

    # Extreme persistence
    results["extreme_persistence"] = compute_extreme_persistence(df, threshold=3.0)

    return results
