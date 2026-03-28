"""HTML report generator with embedded plots."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
import pandas as pd

from hyperoil.config import Config
from hyperoil.research.verdict_schema import PairVerdict
from hyperoil.research.tail_analysis import run_tail_analysis
from hyperoil.research.grid_viability import compute_grid_viability


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _ts_to_dt(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["timestamp"], unit="ms")


def _plot_prices(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    dt = _ts_to_dt(df)

    axes[0].plot(dt, df["price_cl"], label="CL (WTI)", linewidth=0.8)
    axes[0].plot(dt, df["price_brent"], label="BRENTOIL (Brent)", linewidth=0.8)
    axes[0].set_ylabel("Price")
    axes[0].legend()
    axes[0].set_title("Normalized Prices")
    axes[0].grid(True, alpha=0.3)

    # Normalized (base 100)
    cl_norm = df["price_cl"] / df["price_cl"].iloc[0] * 100
    br_norm = df["price_brent"] / df["price_brent"].iloc[0] * 100
    axes[1].plot(dt, cl_norm, label="CL (norm)", linewidth=0.8)
    axes[1].plot(dt, br_norm, label="BRENT (norm)", linewidth=0.8)
    axes[1].set_ylabel("Normalized (base=100)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_spread_zscore(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    dt = _ts_to_dt(df)

    axes[0].plot(dt, df["spread_log"], linewidth=0.7, color="steelblue")
    axes[0].axhline(df["zscore_mean"].iloc[-1] if len(df) > 0 else 0, color="gray", ls="--", alpha=0.5)
    axes[0].set_ylabel("Log Spread")
    axes[0].set_title("Spread and Z-Score")
    axes[0].grid(True, alpha=0.3)

    z = df["zscore"]
    axes[1].plot(dt, z, linewidth=0.7, color="steelblue")
    for level in [1.5, 2.0, 2.5, 3.0]:
        axes[1].axhline(level, color="orange", ls="--", alpha=0.4, linewidth=0.5)
        axes[1].axhline(-level, color="orange", ls="--", alpha=0.4, linewidth=0.5)
    axes[1].axhline(0, color="black", ls="-", alpha=0.3)
    axes[1].fill_between(dt, -1.5, 1.5, alpha=0.05, color="green")
    axes[1].set_ylabel("Z-Score")
    axes[1].set_ylim(-6, 6)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_correlation(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(14, 4))
    dt = _ts_to_dt(df)

    ax.plot(dt, df["correlation_returns"], linewidth=0.8, label="Returns Correlation")
    ax.axhline(0.70, color="green", ls="--", alpha=0.5, label="Threshold (0.70)")
    ax.axhline(0.50, color="red", ls="--", alpha=0.5, label="Min (0.50)")
    ax.set_ylabel("Correlation")
    ax.set_title("Rolling Correlation of Returns")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.5, 1.1)

    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_cointegration(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(14, 4))
    dt = _ts_to_dt(df)

    ax.plot(dt, df["adf_pvalue"], linewidth=0.8, color="purple")
    ax.axhline(0.05, color="green", ls="--", alpha=0.5, label="p=0.05")
    ax.axhline(0.10, color="orange", ls="--", alpha=0.5, label="p=0.10")
    ax.set_ylabel("ADF p-value")
    ax.set_title("Rolling Cointegration (ADF Test)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_halflife_hurst(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    dt = _ts_to_dt(df)

    axes[0].plot(dt, df["halflife"], linewidth=0.8, color="teal")
    axes[0].axhline(6, color="red", ls="--", alpha=0.5)
    axes[0].axhline(168, color="red", ls="--", alpha=0.5)
    axes[0].set_ylabel("Half-life (bars)")
    axes[0].set_title("Half-life and Hurst Exponent")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dt, df["hurst"], linewidth=0.8, color="darkred")
    axes[1].axhline(0.5, color="black", ls="--", alpha=0.5, label="H=0.5 (random walk)")
    axes[1].set_ylabel("Hurst Exponent")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_regime(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(14, 3))
    dt = _ts_to_dt(df)

    colors = {"GOOD": "green", "CAUTION": "orange", "BAD": "red"}
    for regime, color in colors.items():
        mask = df["regime_label"] == regime
        ax.fill_between(dt, 0, 1, where=mask, alpha=0.4, color=color, label=regime)

    ax.set_yticks([])
    ax.set_title("Regime Timeline")
    ax.legend(loc="upper right")

    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_mae_by_level(events: pd.DataFrame, cfg: Config) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))

    data = []
    labels = []
    for lv in cfg.grid.levels:
        mask = events["grid_level"] == lv.label
        subset = events[mask]["mae"]
        if len(subset) > 0:
            data.append(subset.values)
            labels.append(f"{lv.label}\n(z={lv.z})")

    if data:
        bp = ax.boxplot(data, labels=labels, showfliers=True)
        ax.set_ylabel("MAE (z-score units)")
        ax.set_title("MAE Distribution by Grid Level")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No events", ha="center", va="center", transform=ax.transAxes)

    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_halflife_vs_mae(events: pd.DataFrame, df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 6))

    if len(events) > 0 and "mae" in events.columns:
        # Get halflife at each event timestamp
        hl_map = dict(zip(df["timestamp"].values, df["halflife"].values))
        events_hl = events["timestamp"].map(hl_map)

        survived = events["survived_to_halflife"].fillna(False)
        ax.scatter(events_hl[survived], events[survived]["mae"],
                   alpha=0.4, c="green", label="Survived", s=20)
        ax.scatter(events_hl[~survived], events[~survived]["mae"],
                   alpha=0.4, c="red", label="Breached", s=20)
        ax.set_xlabel("Half-life at entry (bars)")
        ax.set_ylabel("MAE (z-score)")
        ax.set_title("Half-life vs MAE (Survival Analysis)")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No events", ha="center", va="center", transform=ax.transAxes)

    fig.tight_layout()
    return _fig_to_base64(fig)


def _verdict_color(verdict: str) -> str:
    return {"GO": "#2ecc71", "CAUTION": "#f39c12", "NO-GO": "#e74c3c"}.get(verdict, "#999")


def generate_report(
    df: pd.DataFrame,
    events: pd.DataFrame,
    verdict: PairVerdict,
    cfg: Config,
    output_path: str = "data/reports/pair_validation.html",
) -> str:
    """Generate HTML report with all analysis sections."""

    # Run analyses
    tail = run_tail_analysis(df, events, cfg)
    grid = compute_grid_viability(events, cfg)

    # Generate plots
    plots = {
        "prices": _plot_prices(df),
        "spread_zscore": _plot_spread_zscore(df),
        "correlation": _plot_correlation(df),
        "cointegration": _plot_cointegration(df),
        "halflife_hurst": _plot_halflife_hurst(df),
        "regime": _plot_regime(df),
        "mae_by_level": _plot_mae_by_level(events, cfg),
        "halflife_vs_mae": _plot_halflife_vs_mae(events, df),
    }

    # Build HTML
    vc = _verdict_color(verdict.verdict)

    # MAE distribution table
    mae_html = tail["mae_distribution"].to_html(index=False, float_format="%.3f") if len(tail["mae_distribution"]) > 0 else "<p>No data</p>"

    # Z transitions table
    zt_html = tail["z_transitions"].to_html(index=False, float_format="%.3f") if len(tail["z_transitions"]) > 0 else "<p>No data</p>"

    # Grid viability table
    grid_html = grid.to_html(index=False, float_format="%.3f") if len(grid) > 0 else "<p>No data</p>"

    # Tail ratios
    tr_html = "<ul>" + "".join(
        f"<li>Horizon {h}h: {v:.3f}</li>" for h, v in tail["tail_ratios"].items()
    ) + "</ul>"

    # Extreme persistence
    ep = tail["extreme_persistence"]
    ep_html = f"Episodes: {ep['count_episodes']}, Max consecutive: {ep['max_consecutive']}, Mean: {ep['mean_consecutive']:.1f}"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>HyperOil - Pair Validation Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #1a1a2e; color: #e0e0e0; }}
h1 {{ color: #fff; border-bottom: 2px solid {vc}; padding-bottom: 10px; }}
h2 {{ color: #ccc; margin-top: 30px; }}
.verdict {{ background: {vc}; color: white; padding: 20px; border-radius: 8px; font-size: 24px; text-align: center; margin: 20px 0; }}
.metric {{ background: #16213e; padding: 15px; border-radius: 6px; margin: 10px 0; }}
.good {{ color: #2ecc71; }} .bad {{ color: #e74c3c; }} .warn {{ color: #f39c12; }}
img {{ max-width: 100%; border-radius: 4px; margin: 10px 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #333; padding: 8px; text-align: right; }}
th {{ background: #16213e; }}
ul {{ list-style: none; padding: 0; }}
li {{ padding: 4px 0; }}
li::before {{ content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; }}
.reason {{ }} .reason li::before {{ background: #2ecc71; }}
.alert {{ }} .alert li::before {{ background: #e74c3c; }}
</style></head><body>

<h1>HyperOil - Pair Validation Report</h1>
<p>{verdict.pair} | {verdict.interval} | {verdict.data_range}</p>

<div class="verdict">
    {verdict.verdict} (Confidence: {verdict.confidence*100:.0f}%)
</div>

<div class="metric">
    <strong>Key Metrics:</strong>
    Half-life: {verdict.halflife_median:.1f} bars |
    Survival: {verdict.survival_rate*100:.0f}% |
    Tail Ratio: {verdict.tail_ratio:.2f} |
    GOOD Regime: {verdict.regime_good_pct*100:.0f}% |
    Grid Levels: {verdict.suggested_grid_levels} (max safe: {verdict.max_safe_level}) |
    Best Entry: z=[{verdict.best_entry_range[0]:.1f}, {verdict.best_entry_range[1]:.1f}]
</div>

<h2>Reasons (passed)</h2>
<div class="reason"><ul>{"".join(f'<li>{r}</li>' for r in verdict.reasons)}</ul></div>

<h2>Alerts (failed)</h2>
<div class="alert"><ul>{"".join(f'<li>{a}</li>' for a in verdict.alerts)}</ul></div>

<h2>1. Prices</h2>
<img src="data:image/png;base64,{plots['prices']}">

<h2>2. Spread + Z-Score</h2>
<img src="data:image/png;base64,{plots['spread_zscore']}">

<h2>3. Correlation</h2>
<img src="data:image/png;base64,{plots['correlation']}">

<h2>4. Cointegration (ADF)</h2>
<img src="data:image/png;base64,{plots['cointegration']}">

<h2>5. Half-life + Hurst</h2>
<img src="data:image/png;base64,{plots['halflife_hurst']}">

<h2>6. Regime Timeline</h2>
<img src="data:image/png;base64,{plots['regime']}">

<h2>7. Tail Analysis</h2>
<h3>MAE Distribution by Level</h3>
{mae_html}
<img src="data:image/png;base64,{plots['mae_by_level']}">

<h3>Z-Score Transitions</h3>
{zt_html}

<h3>Tail Ratios by Horizon</h3>
{tr_html}

<h3>Extreme Persistence (|z| > 3.0)</h3>
<p>{ep_html}</p>

<h2>8. Grid Viability</h2>
{grid_html}

<h2>9. Half-life vs MAE (Survival)</h2>
<img src="data:image/png;base64,{plots['halflife_vs_mae']}">

<h2>10. Verdict</h2>
<div class="verdict">{verdict.verdict}</div>
<p style="text-align:center; color:#888;">Generated by HyperOil Signal Validation Pipeline</p>

</body></html>"""

    # Save
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")

    return str(path)
