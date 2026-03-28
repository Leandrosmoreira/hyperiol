"""Quick data collector - bypasses ORM, uses direct sqlite3 + requests."""
import sys, time, sqlite3, requests
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

DB_PATH = "data/hyperoil.db"
API = "https://api.hyperliquid.xyz"
SYMBOLS = ["xyz:CL", "xyz:BRENTOIL"]
INTERVAL = "1h"
LOOKBACK_DAYS = 45

def fetch_candles(symbol, interval, start_ms, end_ms):
    payload = {
        "type": "candleSnapshot",
        "req": {"coin": symbol, "interval": interval, "startTime": start_ms, "endTime": end_ms}
    }
    r = requests.post(f"{API}/info", json=payload, timeout=30)
    r.raise_for_status()
    return r.json()

def main():
    Path("data").mkdir(exist_ok=True)

    # Create DB
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS candles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        interval TEXT NOT NULL,
        timestamp INTEGER NOT NULL,
        open REAL, high REAL, low REAL, close REAL, volume REAL,
        num_trades INTEGER,
        UNIQUE(symbol, interval, timestamp)
    )""")
    conn.commit()

    end_ms = int(time.time() * 1000)
    start_ms = end_ms - (LOOKBACK_DAYS * 24 * 3600 * 1000)

    for sym in SYMBOLS:
        print(f"Fetching {sym}...", flush=True)
        all_candles = []
        current_start = start_ms

        while current_start < end_ms:
            raw = fetch_candles(sym, INTERVAL, current_start, end_ms)
            if not raw:
                break
            all_candles.extend(raw)
            print(f"  batch: {len(raw)} candles", flush=True)
            if len(raw) < 5000:
                break
            current_start = max(c["T"] for c in raw) + 1

        # Dedup and insert
        seen = set()
        rows = []
        for c in all_candles:
            if c["T"] not in seen:
                seen.add(c["T"])
                rows.append((sym, INTERVAL, c["T"], float(c["o"]), float(c["h"]),
                           float(c["l"]), float(c["c"]), float(c["v"]), int(c["n"])))

        conn.executemany(
            "INSERT OR IGNORE INTO candles (symbol,interval,timestamp,open,high,low,close,volume,num_trades) VALUES (?,?,?,?,?,?,?,?,?)",
            rows
        )
        conn.commit()
        print(f"  {sym}: stored {len(rows)} candles", flush=True)

    # Summary
    for sym in SYMBOLS:
        r = conn.execute("SELECT min(timestamp), max(timestamp), count(*) FROM candles WHERE symbol=?", (sym,)).fetchone()
        if r[2] > 0:
            f = datetime.utcfromtimestamp(r[0]/1000)
            l = datetime.utcfromtimestamp(r[1]/1000)
            print(f"{sym}: {r[2]} candles, {f.date()} to {l.date()}")
        else:
            print(f"{sym}: 0 candles")

    conn.close()
    print("DONE!")

if __name__ == "__main__":
    main()
