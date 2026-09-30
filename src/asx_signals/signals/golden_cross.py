"""Golden cross / death cross signals on any bar series (daily or weekly).

Output columns:
    fast_ma, slow_ma  moving averages of Close
    state             +1 fast above slow, -1 below, 0 while MAs are still warming up
    cross             +1 golden cross on this bar, -1 death cross, 0 otherwise
    long_entry        golden cross AND filters pass  -> buy at next bar's open
    long_exit         death cross                    -> sell at next bar's open
    short_entry       death cross AND filters pass (only if allow_short)
    short_exit        golden cross

Filters (only gate entries, never exits):
    slope_bars    slow MA must be rising (for longs) / falling (for shorts) over N bars
    min_turnover  median daily $ turnover must be at least this, so a $10k order is small
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import StrategyConfig
from .indicators import median_turnover, moving_average


def golden_cross(bars: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    close = bars["Close"]
    out = pd.DataFrame(index=bars.index)
    out["fast_ma"] = moving_average(close, cfg.fast, cfg.ma_type)
    out["slow_ma"] = moving_average(close, cfg.slow, cfg.ma_type)

    valid = out["fast_ma"].notna() & out["slow_ma"].notna()
    state = np.sign(out["fast_ma"] - out["slow_ma"]).where(valid, 0).astype(int)
    # an exact tie keeps the previous side rather than creating a phantom cross
    state = state.replace(0, np.nan).where(valid).ffill().fillna(0).astype(int)
    out["state"] = state

    prev = state.shift(1).fillna(0).astype(int)
    out["cross"] = 0
    out.loc[(prev == -1) & (state == 1), "cross"] = 1
    out.loc[(prev == 1) & (state == -1), "cross"] = -1

    if cfg.slope_bars > 0:
        slope = out["slow_ma"] - out["slow_ma"].shift(cfg.slope_bars)
        up_ok, down_ok = slope > 0, slope < 0
    else:
        up_ok = down_ok = pd.Series(True, index=bars.index)

    bar_days = 5.0 if cfg.timeframe == "weekly" else 1.0
    window = 4 if cfg.timeframe == "weekly" else 20
    out["turnover"] = median_turnover(bars, window=window, bar_days=bar_days)
    liquid = out["turnover"] >= cfg.min_turnover if cfg.min_turnover > 0 else pd.Series(True, index=bars.index)

    out["up_ok"], out["down_ok"], out["liquid"] = up_ok, down_ok, liquid
    out["long_entry"] = (out["cross"] == 1) & up_ok & liquid
    out["long_exit"] = out["cross"] == -1
    out["short_entry"] = (out["cross"] == -1) & down_ok & liquid & cfg.allow_short
    out["short_exit"] = out["cross"] == 1
    return out
