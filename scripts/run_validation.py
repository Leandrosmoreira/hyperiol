"""CLI script to run signal backtest, validation, and generate report."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hyperoil.config import load_config
from hyperoil.signals.pipeline import run_pipeline
from hyperoil.research.signal_backtest import compute_signal_events
from hyperoil.research.pair_validation import validate_pair
from hyperoil.research.report import generate_report


def main():
    cfg = load_config()

    # 1. Run signal pipeline
    print("=" * 60)
    print("Step 1: Running signal pipeline...")
    print("=" * 60)
    df = run_pipeline(cfg)
    print(f"Features: {len(df)} bars\n")

    # 2. Compute signal events
    print("=" * 60)
    print("Step 2: Computing signal events (forward-looking)...")
    print("=" * 60)
    events = compute_signal_events(df, cfg)
    print(f"Signal events: {len(events)}")
    if len(events) > 0:
        print(f"  Directions: {events['direction'].value_counts().to_dict()}")
        print(f"  Grid levels: {events['grid_level'].value_counts().to_dict()}")
        reverted = events['bars_to_exit'].notna().sum()
        print(f"  Reverted: {reverted}/{len(events)} ({reverted/len(events)*100:.0f}%)")
    print()

    # 3. Validate pair
    print("=" * 60)
    print("Step 3: Validating pair...")
    print("=" * 60)
    verdict = validate_pair(df, events, cfg)

    print(f"\n  VERDICT: {verdict.verdict}")
    print(f"  Confidence: {verdict.confidence*100:.0f}%")
    print(f"  Reasons: {len(verdict.reasons)}")
    for r in verdict.reasons:
        print(f"    + {r}")
    print(f"  Alerts: {len(verdict.alerts)}")
    for a in verdict.alerts:
        print(f"    ! {a}")
    print()

    # 4. Generate report
    print("=" * 60)
    print("Step 4: Generating report...")
    print("=" * 60)
    report_path = generate_report(df, events, verdict, cfg)
    print(f"Report saved to: {report_path}")

    # 5. Save verdict JSON
    verdict_path = "data/reports/verdict.json"
    verdict.to_json(verdict_path)
    print(f"Verdict JSON saved to: {verdict_path}")

    print(f"\n{'=' * 60}")
    print(f"DONE - Open {report_path} in your browser")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
