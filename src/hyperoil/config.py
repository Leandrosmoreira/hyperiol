"""Load config.yaml into typed dataclasses."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class SymbolsConfig:
    left: str = "CL"
    right: str = "BRENTOIL"
    dex: str = "xyz"


@dataclass
class DataConfig:
    interval: str = "1h"
    lookback_days: int = 90
    db_path: str = "data/hyperoil.db"


@dataclass
class SignalConfig:
    spread_mode: str = "log"
    hedge_mode: str = "rolling_ols"
    hedge_window: int = 168
    z_window: int = 168
    min_std: float = 0.0001


@dataclass
class GridLevel:
    z: float
    label: str


@dataclass
class GridConfig:
    entry_z: float = 1.5
    exit_z: float = 0.2
    stop_z: float = 4.5
    levels: list[GridLevel] = field(default_factory=list)


@dataclass
class RegimeConfig:
    method: str = "rules"
    min_correlation: float = 0.70
    max_vol_regime: str = "high"
    max_trend_slope: float = 0.01
    kmeans_n_clusters: int = 3


@dataclass
class ValidationConfig:
    min_cointegration_pct: float = 0.70
    halflife_range: list[float] = field(default_factory=lambda: [6, 168])
    max_hurst: float = 0.50
    min_reversion_rate: float = 0.60
    max_mae_p95_z: float = 3.5
    max_mae_p99_z: float = 4.5
    min_correlation: float = 0.70
    min_correlation_pct: float = 0.70
    min_survival_rate: float = 0.50
    min_regime_good_duration_mult: float = 2.0
    min_tail_ratio: float = 1.5
    max_z_transition_2to5_pct: float = 0.05


@dataclass
class VolatilityConfig:
    window: int = 24
    regime_thresholds: dict[str, float] = field(
        default_factory=lambda: {"low": 0.25, "normal": 0.50, "high": 0.75}
    )


@dataclass
class Config:
    symbols: SymbolsConfig = field(default_factory=SymbolsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    volatility: VolatilityConfig = field(default_factory=VolatilityConfig)


def _build_config(raw: dict) -> Config:
    """Build Config from raw yaml dict."""
    cfg = Config()

    if "symbols" in raw:
        cfg.symbols = SymbolsConfig(**raw["symbols"])

    if "data" in raw:
        cfg.data = DataConfig(**raw["data"])

    if "signal" in raw:
        cfg.signal = SignalConfig(**raw["signal"])

    if "grid" in raw:
        g = raw["grid"]
        levels = [GridLevel(**lv) for lv in g.pop("levels", [])]
        cfg.grid = GridConfig(**g, levels=levels)

    if "regime" in raw:
        cfg.regime = RegimeConfig(**raw["regime"])

    if "validation" in raw:
        cfg.validation = ValidationConfig(**raw["validation"])

    if "volatility" in raw:
        cfg.volatility = VolatilityConfig(**raw["volatility"])

    return cfg


def load_config(path: str | Path | None = None) -> Config:
    """Load config from yaml file. Defaults to config.yaml in project root."""
    if path is None:
        path = Path(os.environ.get("HYPEROIL_CONFIG", "config.yaml"))
    path = Path(path)
    if not path.exists():
        return Config()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _build_config(raw)
