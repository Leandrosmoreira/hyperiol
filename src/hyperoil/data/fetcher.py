"""Hyperliquid data fetcher with symbol verification and candle pagination."""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests


API_URL = "https://api.hyperliquid.xyz"


@dataclass
class CandleRow:
    """Normalized candle data."""
    symbol: str
    interval: str
    timestamp: int  # epoch ms
    open: float
    high: float
    low: float
    close: float
    volume: float
    num_trades: int


class HyperliquidFetcher:
    """Fetches candle data from Hyperliquid with pagination and symbol verification.

    Uses raw HTTP instead of SDK for better control over HIP-3 dex endpoints.
    """

    MAX_CANDLES_PER_REQUEST = 5000

    def __init__(self, base_url: str = API_URL):
        self.base_url = base_url

    def _post(self, payload: dict) -> dict | list:
        r = requests.post(f"{self.base_url}/info", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()

    def get_dex_symbols(self, dex: str) -> dict[str, dict]:
        """Get all symbols from a HIP-3 dex. Returns {short_name: full_asset_info}."""
        data = self._post({"type": "metaAndAssetCtxs", "dex": dex})
        meta = data[0] if isinstance(data, list) else data
        universe = meta.get("universe", [])
        result = {}
        for asset in universe:
            full_name = asset.get("name", "")
            # e.g. "xyz:CL" -> short = "CL"
            short = full_name.split(":")[-1] if ":" in full_name else full_name
            result[short] = {**asset, "canonical": full_name}
        return result

    def get_main_symbols(self) -> dict[str, dict]:
        """Get all main perp symbols. Returns {name: asset_info}."""
        data = self._post({"type": "meta"})
        universe = data.get("universe", [])
        return {a["name"]: a for a in universe}

    def verify_symbols(self, symbols: list[str], dex: str | None = None) -> dict[str, str | None]:
        """Verify symbols exist. Returns {input_name: canonical_name_or_None}.

        If dex is provided, checks HIP-3 dex. Otherwise checks main perps.
        """
        if dex:
            available = self.get_dex_symbols(dex)
        else:
            available = self.get_main_symbols()

        result = {}
        for sym in symbols:
            if sym in available:
                info = available[sym]
                result[sym] = info.get("canonical", info.get("name", sym))
            else:
                result[sym] = None
        return result

    def list_all_symbols(self, dex: str | None = None) -> list[str]:
        """List all available symbol names."""
        if dex:
            return sorted(self.get_dex_symbols(dex).keys())
        return sorted(self.get_main_symbols().keys())

    def fetch_candles(
        self,
        symbol: str,
        interval: str,
        start_time: int,
        end_time: int | None = None,
    ) -> list[CandleRow]:
        """Fetch candles with automatic pagination (max 5000 per request).

        Args:
            symbol: Canonical symbol name with dex prefix (e.g. "xyz:CL")
            interval: Candle interval, e.g. "1h", "15m", "4h"
            start_time: Start timestamp in epoch ms
            end_time: End timestamp in epoch ms (default: now)

        Returns:
            List of CandleRow sorted by timestamp
        """
        if end_time is None:
            end_time = int(time.time() * 1000)

        all_candles: list[CandleRow] = []
        current_start = start_time

        while current_start < end_time:
            payload = {
                "type": "candleSnapshot",
                "req": {
                    "coin": symbol,
                    "interval": interval,
                    "startTime": current_start,
                    "endTime": end_time,
                },
            }
            raw = self._post(payload)

            if not raw:
                break

            batch: list[CandleRow] = []
            for c in raw:
                row = CandleRow(
                    symbol=symbol,
                    interval=interval,
                    timestamp=c["T"],
                    open=float(c["o"]),
                    high=float(c["h"]),
                    low=float(c["l"]),
                    close=float(c["c"]),
                    volume=float(c["v"]),
                    num_trades=int(c["n"]),
                )
                batch.append(row)

            all_candles.extend(batch)

            if len(raw) < self.MAX_CANDLES_PER_REQUEST:
                break

            # Advance past the last candle
            last_ts = max(c["T"] for c in raw)
            current_start = last_ts + 1

        # Deduplicate by timestamp
        seen: set[int] = set()
        unique: list[CandleRow] = []
        for c in all_candles:
            if c.timestamp not in seen:
                seen.add(c.timestamp)
                unique.append(c)

        unique.sort(key=lambda x: x.timestamp)
        return unique
