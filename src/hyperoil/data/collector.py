"""Orchestrates data collection: fetch from Hyperliquid, upsert into SQLite."""

from __future__ import annotations

import time
from datetime import datetime, timedelta

from rich.console import Console
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from hyperoil.config import Config
from hyperoil.db import init_db, get_session
from hyperoil.models import Candle
from hyperoil.data.fetcher import HyperliquidFetcher

console = Console()


class DataCollector:
    """Collects candle data for configured symbols and stores in SQLite."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.fetcher = HyperliquidFetcher()
        self.engine = init_db(cfg.data.db_path)

    def verify_symbols(self) -> dict[str, str | None]:
        """Step zero: verify both symbols exist on Hyperliquid."""
        symbols = [self.cfg.symbols.left, self.cfg.symbols.right]
        dex = self.cfg.symbols.dex or None
        result = self.fetcher.verify_symbols(symbols, dex=dex)

        for sym, canonical in result.items():
            if canonical is None:
                console.print(f"[red]SYMBOL NOT FOUND: {sym}[/red]")
                available = self.fetcher.list_all_symbols(dex=dex)
                matches = [s for s in available if sym.lower() in s.lower()]
                if matches:
                    console.print(f"[yellow]Similar symbols: {matches[:20]}[/yellow]")
                else:
                    console.print(f"[yellow]Total available: {len(available)} symbols[/yellow]")
            else:
                console.print(f"[green]OK: {sym} -> {canonical}[/green]")

        return result

    def _get_last_timestamp(self, symbol: str, interval: str) -> int | None:
        """Get the last stored timestamp for a symbol/interval pair."""
        session = get_session(self.engine)
        try:
            stmt = (
                select(Candle.timestamp)
                .where(Candle.symbol == symbol, Candle.interval == interval)
                .order_by(Candle.timestamp.desc())
                .limit(1)
            )
            result = session.execute(stmt).scalar()
            return result
        finally:
            session.close()

    def _upsert_candles(self, candles: list) -> int:
        """Insert candles, skip duplicates. Returns count of new rows."""
        if not candles:
            return 0

        session = get_session(self.engine)
        count = 0
        try:
            for c in candles:
                stmt = sqlite_insert(Candle).values(
                    symbol=c.symbol,
                    interval=c.interval,
                    timestamp=c.timestamp,
                    open=c.open,
                    high=c.high,
                    low=c.low,
                    close=c.close,
                    volume=c.volume,
                    num_trades=c.num_trades,
                ).on_conflict_do_nothing(index_elements=["symbol", "interval", "timestamp"])
                result = session.execute(stmt)
                count += result.rowcount
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        return count

    def collect_symbol(self, symbol: str, canonical: str) -> int:
        """Collect candles for a single symbol. Returns count of new rows."""
        interval = self.cfg.data.interval

        # Determine start time
        last_ts = self._get_last_timestamp(canonical, interval)
        if last_ts is not None:
            start_time = last_ts + 1
            console.print(
                f"  Resuming {symbol} from {datetime.utcfromtimestamp(start_time / 1000)}"
            )
        else:
            start_time = int(
                (datetime.utcnow() - timedelta(days=self.cfg.data.lookback_days)).timestamp()
                * 1000
            )
            console.print(
                f"  Starting {symbol} from {self.cfg.data.lookback_days} days ago"
            )

        end_time = int(time.time() * 1000)

        console.print(f"  Fetching {canonical} ({interval})...")
        candles = self.fetcher.fetch_candles(
            symbol=canonical,
            interval=interval,
            start_time=start_time,
            end_time=end_time,
        )
        console.print(f"  Got {len(candles)} candles from API")

        new_count = self._upsert_candles(candles)
        console.print(f"  Inserted {new_count} new rows")

        return new_count

    def collect_all(self) -> dict[str, int]:
        """Collect data for both symbols. Returns {symbol: new_row_count}."""
        console.print("[bold]Step 0: Verifying symbols...[/bold]")
        verified = self.verify_symbols()

        # Check both exist
        missing = [s for s, c in verified.items() if c is None]
        if missing:
            console.print(f"[red bold]ABORT: Missing symbols: {missing}[/red bold]")
            console.print("[red]Cannot proceed without both symbols.[/red]")
            return {}

        results = {}
        for sym in [self.cfg.symbols.left, self.cfg.symbols.right]:
            canonical = verified[sym]
            console.print(f"\n[bold]Collecting {sym} ({canonical})...[/bold]")
            count = self.collect_symbol(sym, canonical)
            results[sym] = count

        # Summary
        console.print("\n[bold green]Collection complete![/bold green]")
        session = get_session(self.engine)
        try:
            for sym in [self.cfg.symbols.left, self.cfg.symbols.right]:
                canonical = verified[sym]
                stmt = (
                    select(Candle)
                    .where(
                        Candle.symbol == canonical,
                        Candle.interval == self.cfg.data.interval,
                    )
                    .order_by(Candle.timestamp)
                )
                rows = session.execute(stmt).scalars().all()
                if rows:
                    first = datetime.utcfromtimestamp(rows[0].timestamp / 1000)
                    last = datetime.utcfromtimestamp(rows[-1].timestamp / 1000)
                    console.print(
                        f"  {sym}: {len(rows)} total candles, "
                        f"{first.date()} to {last.date()}"
                    )
                else:
                    console.print(f"  {sym}: 0 candles")
        finally:
            session.close()

        return results
