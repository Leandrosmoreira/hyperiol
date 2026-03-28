"""Pair validation — applies GO/NO-GO criteria and produces verdict."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from hyperoil.config import Config
from hyperoil.research.verdict_schema import PairVerdict
from hyperoil.research.tail_analysis import run_tail_analysis
from hyperoil.research.grid_viability import compute_grid_viability


def validate_pair(
    df: pd.DataFrame,
    events: pd.DataFrame,
    cfg: Config,
) -> PairVerdict:
    """Run all validation criteria and produce a PairVerdict."""
    v = cfg.validation
    verdict = PairVerdict(
        pair=f"{cfg.symbols.left}/{cfg.symbols.right}",
        interval=cfg.data.interval,
    )

    # Data range
    if len(df) > 0:
        first = datetime.utcfromtimestamp(df["timestamp"].iloc[0] / 1000)
        last = datetime.utcfromtimestamp(df["timestamp"].iloc[-1] / 1000)
        verdict.data_range = f"{first.date()} -> {last.date()}"

    reasons = []
    alerts = []
    criteria_passed = 0
    criteria_total = 0

    # --- 1. Cointegration ---
    criteria_total += 1
    coint_pct = df["is_cointegrated"].mean() if "is_cointegrated" in df.columns else 0
    if coint_pct >= v.min_cointegration_pct:
        criteria_passed += 1
        reasons.append(f"Cointegration stable ({coint_pct*100:.0f}%)")
    else:
        alerts.append(f"Cointegration weak ({coint_pct*100:.0f}% < {v.min_cointegration_pct*100:.0f}%)")

    # --- 2. Half-life ---
    criteria_total += 1
    hl = df["halflife"].dropna()
    hl_median = hl.median() if len(hl) > 0 else np.nan
    verdict.halflife_median = float(hl_median) if not np.isnan(hl_median) else 0.0
    if not np.isnan(hl_median) and v.halflife_range[0] <= hl_median <= v.halflife_range[1]:
        criteria_passed += 1
        reasons.append(f"Half-life {hl_median:.1f} bars")
    else:
        alerts.append(f"Half-life {hl_median:.1f} outside [{v.halflife_range[0]}, {v.halflife_range[1]}]")

    # --- 3. Hurst ---
    criteria_total += 1
    h = df["hurst"].dropna()
    h_median = h.median() if len(h) > 0 else np.nan
    if not np.isnan(h_median) and h_median < v.max_hurst:
        criteria_passed += 1
        reasons.append(f"Hurst {h_median:.3f} (mean reverting)")
    else:
        alerts.append(f"Hurst {h_median:.3f} >= {v.max_hurst} (not mean reverting)")

    # --- 4. Reversion rate ---
    criteria_total += 1
    if len(events) > 0:
        reverted = events["bars_to_exit"].notna().mean()
        if reverted >= v.min_reversion_rate:
            criteria_passed += 1
            reasons.append(f"Reversion rate {reverted*100:.0f}%")
        else:
            alerts.append(f"Reversion rate {reverted*100:.0f}% < {v.min_reversion_rate*100:.0f}%")
    else:
        alerts.append("No signal events generated")

    # --- 5. MAE p95 ---
    criteria_total += 1
    if len(events) > 0:
        mae_p95 = events["mae"].quantile(0.95)
        if mae_p95 < v.max_mae_p95_z:
            criteria_passed += 1
            reasons.append(f"MAE p95 = {mae_p95:.2f}z")
        else:
            alerts.append(f"MAE p95 = {mae_p95:.2f}z >= {v.max_mae_p95_z}")

    # --- 6. MAE p99 ---
    criteria_total += 1
    if len(events) > 0:
        mae_p99 = events["mae"].quantile(0.99)
        if mae_p99 < v.max_mae_p99_z:
            criteria_passed += 1
            reasons.append(f"MAE p99 = {mae_p99:.2f}z")
        else:
            alerts.append(f"MAE p99 = {mae_p99:.2f}z >= {v.max_mae_p99_z}")

    # --- 7. Correlation ---
    criteria_total += 1
    corr = df["correlation_returns"].dropna()
    corr_above = (corr >= v.min_correlation).mean() if len(corr) > 0 else 0
    if corr_above >= v.min_correlation_pct:
        criteria_passed += 1
        reasons.append(f"Correlation above {v.min_correlation} for {corr_above*100:.0f}% of time")
    else:
        alerts.append(f"Correlation above {v.min_correlation} only {corr_above*100:.0f}%")

    # --- 8. Grid viability ---
    criteria_total += 1
    grid_df = compute_grid_viability(events, cfg)
    viable_levels = grid_df[grid_df["reversion_pct"] >= v.min_reversion_rate]
    if len(viable_levels) >= 2:
        criteria_passed += 1
        reasons.append(f"{len(viable_levels)} grid levels viable")
    else:
        alerts.append(f"Only {len(viable_levels)} grid levels viable (need >= 2)")

    # --- 9. Survival rate ---
    criteria_total += 1
    if len(events) > 0:
        sth = events["survived_to_halflife"].dropna()
        survival = sth.mean() if len(sth) > 0 else 0
        verdict.survival_rate = float(survival)
        if survival >= v.min_survival_rate:
            criteria_passed += 1
            reasons.append(f"Survival rate {survival*100:.0f}%")
        else:
            alerts.append(f"Survival rate {survival*100:.0f}% < {v.min_survival_rate*100:.0f}%")

    # --- 10. Regime GOOD duration ---
    criteria_total += 1
    regime_good_pct = (df["regime_label"] == "GOOD").mean() if "regime_label" in df.columns else 0
    verdict.regime_good_pct = float(regime_good_pct)
    # Check if GOOD regime duration is adequate
    if regime_good_pct >= 0.30:  # At least 30% of time in GOOD regime
        criteria_passed += 1
        reasons.append(f"GOOD regime {regime_good_pct*100:.0f}% of time")
    else:
        alerts.append(f"GOOD regime only {regime_good_pct*100:.0f}%")

    # --- 11. Tail ratio ---
    criteria_total += 1
    tail_results = run_tail_analysis(df, events, cfg)
    tr_24 = tail_results["tail_ratios"].get(24, np.nan)
    verdict.tail_ratio = float(tr_24) if not np.isnan(tr_24) else 0.0
    if not np.isnan(tr_24) and tr_24 >= v.min_tail_ratio:
        criteria_passed += 1
        reasons.append(f"Tail ratio {tr_24:.2f}")
    else:
        alerts.append(f"Tail ratio {tr_24:.2f} < {v.min_tail_ratio}")

    # --- 12. Z transition 2->5 ---
    criteria_total += 1
    z_trans = tail_results["z_transitions"]
    trans_2_5 = z_trans[(z_trans["entry_z"] == 2.0) & (z_trans["target_z"] == 5.0)]
    if len(trans_2_5) > 0:
        pct_2_5 = trans_2_5.iloc[0]["transition_pct"]
        if not np.isnan(pct_2_5) and pct_2_5 <= v.max_z_transition_2to5_pct:
            criteria_passed += 1
            reasons.append(f"Z 2->5 transition {pct_2_5*100:.1f}%")
        else:
            alerts.append(f"Z 2->5 transition {pct_2_5*100:.1f}% > {v.max_z_transition_2to5_pct*100:.0f}%")
    else:
        criteria_passed += 1  # No data = no transitions observed

    # --- Verdict ---
    confidence = criteria_passed / criteria_total if criteria_total > 0 else 0
    verdict.confidence = confidence
    verdict.reasons = reasons
    verdict.alerts = alerts

    if confidence >= 0.75:
        verdict.verdict = "GO"
    elif confidence >= 0.50:
        verdict.verdict = "CAUTION"
    else:
        verdict.verdict = "NO-GO"

    # Best entry range and grid levels
    if len(grid_df) > 0:
        safe = grid_df[grid_df["survival_pct"] >= 0.60]
        if len(safe) > 0:
            verdict.best_entry_range = (safe["entry_z"].min(), safe["entry_z"].max())
            verdict.suggested_grid_levels = len(safe)
            verdict.max_safe_level = safe.iloc[-1]["level"]
        elif len(viable_levels) > 0:
            verdict.best_entry_range = (viable_levels["entry_z"].min(), viable_levels["entry_z"].max())
            verdict.suggested_grid_levels = len(viable_levels)
            verdict.max_safe_level = viable_levels.iloc[-1]["level"]

    return verdict
