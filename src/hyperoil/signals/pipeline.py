"""Signal pipeline — orchestrates all signal modules into a final features DataFrame."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import select

from hyperoil.config import Config
from hyperoil.db import get_engine, get_session
from hyperoil.models import Candle, Feature
from hyperoil.signals.prices import load_and_align
from hyperoil.signals.spread import compute_spread
from hyperoil.signals.zscore import compute_zscore
from hyperoil.signals.volatility import compute_volatility
from hyperoil.signals.correlation import compute_correlation
from hyperoil.signals.cointegration import compute_cointegration
from hyperoil.signals.mean_reversion import compute_mean_reversion
from hyperoil.signals.regime_filter import compute_regime


def load_candles(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load candle data for both symbols from SQLite."""
    engine = get_engine(cfg.data.db_path)
    dex = cfg.symbols.dex

    left_sym = f"{dex}:{cfg.symbols.left}" if dex else cfg.symbols.left
    right_sym = f"{dex}:{cfg.symbols.right}" if dex else cfg.symbols.right

    def _load(symbol: str) -> pd.DataFrame:
        session = get_session(engine)
        try:
            stmt = (
                select(Candle)
                .where(Candle.symbol == symbol, Candle.interval == cfg.data.interval)
                .order_by(Candle.timestamp)
            )
            rows = session.execute(stmt).scalars().all()
            if not rows:
                return pd.DataFrame()
            data = [
                {
                    "timestamp": r.timestamp,
                    "open": r.open,
                    "high": r.high,
                    "low": r.low,
                    "close": r.close,
                    "volume": r.volume,
                }
                for r in rows
            ]
            return pd.DataFrame(data)
        finally:
            session.close()

    return _load(left_sym), _load(right_sym)


def run_pipeline(cfg: Config) -> pd.DataFrame:
    """Run the full signal pipeline.

    Returns:
        DataFrame with all feature columns, indexed by timestamp.
    """
    # 1. Load and align
    df_cl, df_brent = load_candles(cfg)
    if df_cl.empty or df_brent.empty:
        raise ValueError("No candle data. Run collect_data.py first.")

    df = load_and_align(df_cl, df_brent)
    print(f"Aligned: {len(df)} bars")

    # 2. Spread + hedge ratio
    spread_col = f"spread_{cfg.signal.spread_mode}"
    df = compute_spread(
        df,
        mode=cfg.signal.spread_mode,
        hedge_mode=cfg.signal.hedge_mode,
        hedge_window=cfg.signal.hedge_window,
    )
    print(f"Spread computed (mode={cfg.signal.spread_mode}, hedge={cfg.signal.hedge_mode})")

    # 3. Z-score
    df = compute_zscore(
        df,
        spread_col=spread_col,
        window=cfg.signal.z_window,
        min_std=cfg.signal.min_std,
    )
    print(f"Z-score computed (window={cfg.signal.z_window})")

    # 4. Volatility
    df = compute_volatility(
        df,
        window=cfg.volatility.window,
        regime_thresholds=cfg.volatility.regime_thresholds,
    )
    print("Volatility computed")

    # 5. Correlation
    df = compute_correlation(df, window=cfg.signal.z_window)
    print("Correlation computed")

    # 6. Cointegration (ADF)
    df = compute_cointegration(df, spread_col=spread_col)
    print("Cointegration computed")

    # 7. Mean reversion (half-life + Hurst)
    df = compute_mean_reversion(df, spread_col=spread_col)
    print("Mean reversion computed")

    # 8. Regime filter
    df = compute_regime(
        df,
        min_correlation=cfg.regime.min_correlation,
        max_vol_regime=cfg.regime.max_vol_regime,
        max_trend_slope=cfg.regime.max_trend_slope,
        spread_col=spread_col,
    )
    print("Regime filter computed")

    # Drop rows with NaN in critical columns
    valid_before = len(df)
    df = df.dropna(subset=["zscore", "hedge_ratio"]).reset_index(drop=True)
    print(f"Dropped {valid_before - len(df)} rows with NaN, {len(df)} remaining")

    return df


def save_features(df: pd.DataFrame, cfg: Config) -> int:
    """Save features DataFrame to SQLite. Returns row count."""
    engine = get_engine(cfg.data.db_path)
    session = get_session(engine)

    try:
        # Clear existing features for this interval
        session.query(Feature).filter(Feature.interval == cfg.data.interval).delete()
        session.commit()

        count = 0
        for _, row in df.iterrows():
            feat = Feature(
                interval=cfg.data.interval,
                timestamp=int(row["timestamp"]),
                price_cl=row.get("price_cl"),
                price_brent=row.get("price_brent"),
                ret_cl=row.get("ret_cl"),
                ret_brent=row.get("ret_brent"),
                hedge_ratio=row.get("hedge_ratio"),
                spread_linear=row.get("spread_linear"),
                spread_log=row.get("spread_log"),
                zscore=row.get("zscore"),
                zscore_mean=row.get("zscore_mean"),
                zscore_std=row.get("zscore_std"),
                vol_cl=row.get("vol_cl"),
                vol_brent=row.get("vol_brent"),
                vol_spread=row.get("vol_spread"),
                vol_regime=row.get("vol_regime"),
                correlation_prices=row.get("correlation_prices"),
                correlation_returns=row.get("correlation_returns"),
                adf_pvalue=row.get("adf_pvalue"),
                is_cointegrated=row.get("is_cointegrated"),
                halflife=row.get("halflife"),
                hurst=row.get("hurst"),
                regime_label=row.get("regime_label"),
                regime_valid=row.get("regime_valid"),
            )
            session.add(feat)
            count += 1

        session.commit()
        return count
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
