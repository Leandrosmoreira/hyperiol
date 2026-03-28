"""SQLAlchemy ORM models for hyperoil."""

from sqlalchemy import (
    Column,
    Float,
    Integer,
    String,
    Boolean,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class Candle(Base):
    __tablename__ = "candles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String, nullable=False)
    interval = Column(String, nullable=False)
    timestamp = Column(Integer, nullable=False)  # epoch ms
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    num_trades = Column(Integer, nullable=True)

    __table_args__ = (
        UniqueConstraint("symbol", "interval", "timestamp", name="uq_candle"),
    )


class Feature(Base):
    __tablename__ = "features"

    id = Column(Integer, primary_key=True, autoincrement=True)
    interval = Column(String, nullable=False)
    timestamp = Column(Integer, nullable=False)  # epoch ms

    price_cl = Column(Float)
    price_brent = Column(Float)
    ret_cl = Column(Float)
    ret_brent = Column(Float)

    hedge_ratio = Column(Float)
    spread_linear = Column(Float)
    spread_log = Column(Float)

    zscore = Column(Float)
    zscore_mean = Column(Float)
    zscore_std = Column(Float)

    vol_cl = Column(Float)
    vol_brent = Column(Float)
    vol_spread = Column(Float)
    vol_regime = Column(String)

    correlation_prices = Column(Float)
    correlation_returns = Column(Float)

    adf_pvalue = Column(Float)
    is_cointegrated = Column(Boolean)

    halflife = Column(Float)
    hurst = Column(Float)

    regime_label = Column(String)
    regime_valid = Column(Boolean)

    __table_args__ = (
        UniqueConstraint("interval", "timestamp", name="uq_feature"),
    )


class SignalEvent(Base):
    __tablename__ = "signal_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(Integer, nullable=False)
    interval = Column(String, nullable=False)
    direction = Column(String, nullable=False)  # "long_spread" | "short_spread"
    entry_zscore = Column(Float, nullable=False)
    grid_level = Column(String)

    regime_valid = Column(Boolean)
    regime_label = Column(String)

    bars_to_mean = Column(Integer)     # bars until z crosses 0
    bars_to_exit = Column(Integer)     # bars until |z| < exit_z

    mae = Column(Float)               # max adverse z-score excursion
    mfe = Column(Float)               # max favorable z-score excursion

    survived_to_halflife = Column(Boolean)

    pnl_zscore_6 = Column(Float)
    pnl_zscore_12 = Column(Float)
    pnl_zscore_24 = Column(Float)
    pnl_zscore_48 = Column(Float)
    pnl_zscore_72 = Column(Float)
