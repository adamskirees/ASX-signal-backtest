"""Load strategy/backtest settings from config/strategies.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.environ.get("ASX_CONFIG_DIR", REPO_ROOT / "config"))
DATA_DIR = Path(os.environ.get("ASX_DATA_DIR", REPO_ROOT / "data"))
REPORTS_DIR = Path(os.environ.get("ASX_REPORTS_DIR", REPO_ROOT / "reports"))


@dataclass
class Costs:
    commission_pct: float = 0.0008
    commission_min: float = 6.0
    slippage_pct: float = 0.001

    def commission(self, notional: float) -> float:
        return max(self.commission_min, abs(notional) * self.commission_pct)


@dataclass
class StrategyConfig:
    name: str
    timeframe: str  # "weekly" | "daily"
    fast: int = 0
    slow: int = 0
    ma_type: str = "sma"
    slope_bars: int = 0
    min_turnover: float = 0.0
    allow_short: bool = False
    horizons: list[int] = field(default_factory=lambda: [5, 10, 20])
    description: str = ""
    filters: dict = field(default_factory=dict)  # see signals/filters.py
    entry: str = "cross"  # "cross": buy on the cross bar only; "state": buy when trend + all filters first agree
    kind: str = "golden_cross"  # "golden_cross" | "oversold_reversal" | "combo"
    reversal: dict = field(default_factory=dict)  # oversold_reversal settings, see signals/reversal.py
    exits: dict = field(default_factory=dict)  # stop_loss_pct, trailing_stop_pct, max_hold_bars (0/absent = off)
    combine: list = field(default_factory=list)  # combo only: strategy names sharing one portfolio, in priority order

    def __post_init__(self):
        if self.timeframe not in ("weekly", "daily"):
            raise ValueError(f"{self.name}: timeframe must be 'weekly' or 'daily'")
        if self.kind not in ("golden_cross", "oversold_reversal", "combo"):
            raise ValueError(f"{self.name}: kind must be golden_cross, oversold_reversal or combo")
        if self.kind == "combo":
            if self.timeframe != "daily" or len(self.combine) < 2:
                raise ValueError(f"{self.name}: combo needs timeframe: daily and at least 2 strategies in combine")
            return
        unknown = set(self.exits) - {"stop_loss_pct", "trailing_stop_pct", "max_hold_bars"}
        if unknown:
            raise ValueError(f"{self.name}: unknown exits {sorted(unknown)}")
        if self.kind == "oversold_reversal" and self.entry != "cross":
            raise ValueError(f"{self.name}: oversold_reversal strategies use entry: cross")
        if self.entry not in ("cross", "state"):
            raise ValueError(f"{self.name}: entry must be 'cross' or 'state'")
        if self.fast >= self.slow:
            raise ValueError(f"{self.name}: fast MA ({self.fast}) must be shorter than slow ({self.slow})")


@dataclass
class Settings:
    benchmark: str
    train_test_split: str
    costs: Costs
    trade_size: float
    max_positions: int
    sizing: str
    strategies: dict[str, StrategyConfig]
    walk_forward: dict = field(default_factory=dict)
    ranking: dict = field(default_factory=dict)


def load_settings(path: Path | None = None) -> Settings:
    path = path or CONFIG_DIR / "strategies.yaml"
    raw = yaml.safe_load(Path(path).read_text())
    strategies = {name: StrategyConfig(name=name, **cfg) for name, cfg in raw["strategies"].items()}
    port = raw.get("portfolio", {})
    return Settings(
        benchmark=raw.get("benchmark", "^AXJO"),
        train_test_split=str(raw.get("train_test_split", "2018-01-01")),
        costs=Costs(**raw.get("costs", {})),
        trade_size=float(port.get("trade_size", 10000)),
        max_positions=int(port.get("max_positions", 25)),
        sizing=str(port.get("sizing", "fixed")),
        strategies=strategies,
        walk_forward=raw.get("walk_forward", {}) or {},
        ranking=_ranking_settings(raw.get("ranking")),
    )


def _ranking_settings(raw):
    from .ranking import settings
    return settings(raw)


def load_watchlist(path: Path | None = None) -> list[str]:
    path = path or CONFIG_DIR / "watchlist.txt"
    tickers: list[str] = []
    for line in Path(path).read_text().splitlines():
        t = line.split("#", 1)[0].strip().upper()
        if t and t not in tickers:
            tickers.append(t)
    return tickers
