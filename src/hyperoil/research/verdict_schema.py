"""Structured verdict schema — the single source of truth for the pair validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class PairVerdict:
    pair: str = ""                          # "CL/BRENTOIL"
    interval: str = ""                      # "1h"
    data_range: str = ""                    # "2025-12-01 -> 2026-03-28"
    verdict: str = ""                       # "GO" | "NO-GO" | "CAUTION"
    confidence: float = 0.0                 # 0.0 to 1.0 (% of criteria passed)
    reasons: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    best_entry_range: tuple[float, float] = (0.0, 0.0)
    suggested_grid_levels: int = 0
    max_safe_level: str = ""                # "L3"
    halflife_median: float = 0.0
    survival_rate: float = 0.0
    tail_ratio: float = 0.0
    regime_good_pct: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["best_entry_range"] = list(d["best_entry_range"])
        return d

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize to JSON. Optionally write to file."""
        data = self.to_dict()
        text = json.dumps(data, indent=2, ensure_ascii=False)
        if path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return text
