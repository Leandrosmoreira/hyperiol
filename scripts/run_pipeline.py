"""CLI script to compute all signal features."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hyperoil.config import load_config
from hyperoil.signals.pipeline import run_pipeline, save_features


def main():
    cfg = load_config()

    print("Running signal pipeline...")
    df = run_pipeline(cfg)

    print(f"\nSaving {len(df)} feature rows to SQLite...")
    count = save_features(df, cfg)
    print(f"Saved {count} rows.")

    # Quick summary
    print("\n--- Summary ---")
    print(f"Bars: {len(df)}")
    print(f"Z-score range: [{df['zscore'].min():.2f}, {df['zscore'].max():.2f}]")
    print(f"Z-score mean: {df['zscore'].mean():.4f}")
    print(f"Hedge ratio mean: {df['hedge_ratio'].mean():.4f}")

    if "correlation_returns" in df.columns:
        corr = df["correlation_returns"].dropna()
        print(f"Correlation (returns): mean={corr.mean():.3f}, min={corr.min():.3f}")

    if "halflife" in df.columns:
        hl = df["halflife"].dropna()
        if len(hl) > 0:
            print(f"Half-life: median={hl.median():.1f}, mean={hl.mean():.1f}")

    if "hurst" in df.columns:
        h = df["hurst"].dropna()
        if len(h) > 0:
            print(f"Hurst: median={h.median():.3f}")

    if "regime_label" in df.columns:
        regime_counts = df["regime_label"].value_counts()
        total = len(df)
        print(f"Regime distribution:")
        for label, count in regime_counts.items():
            print(f"  {label}: {count} ({count/total*100:.1f}%)")


if __name__ == "__main__":
    main()
