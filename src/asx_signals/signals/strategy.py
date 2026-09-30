"""One place that turns raw daily data into bars + signals for a strategy.

Both the backtest and the live scan call this, so they can never disagree about a signal.
"""
from __future__ import annotations

import pandas as pd

from ..config import StrategyConfig
from ..data.bars import adjust, make_bars
from .filters import apply_filters
from .golden_cross import golden_cross
from .reversal import oversold_reversal


def build_signals(daily: pd.DataFrame, cfg: StrategyConfig, as_of: pd.Timestamp | None,
                  bench_daily: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = make_bars(daily, cfg.timeframe, as_of)
    sig = oversold_reversal(bars, cfg) if cfg.kind == "oversold_reversal" else golden_cross(bars, cfg)
    if cfg.filters or cfg.entry == "state":
        daily_bars = adjust(daily)
        if as_of is not None:
            daily_bars = daily_bars[daily_bars.index <= as_of]
        bench_d = bench_bars = None
        if bench_daily is not None:
            bench_d = adjust(bench_daily)
            if as_of is not None:
                bench_d = bench_d[bench_d.index <= as_of]
            bench_bars = make_bars(bench_daily, cfg.timeframe, as_of)
        sig = apply_filters(bars, sig, cfg, daily_bars, bench_d, bench_bars)
    return bars, sig
