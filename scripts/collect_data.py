"""CLI script to collect historical candle data from Hyperliquid."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hyperoil.config import load_config
from hyperoil.data.collector import DataCollector


def main():
    cfg = load_config()
    collector = DataCollector(cfg)
    results = collector.collect_all()

    if not results:
        print("\nCollection failed. Check symbol availability.")
        sys.exit(1)

    print("\nDone.")


if __name__ == "__main__":
    main()
