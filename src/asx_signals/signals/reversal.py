"""Oversold reversal ("the CSL setup"): a stock that was in a long-term uptrend falls far below its
long-term average, then shows signs of turning. Buy the turn, sell on the way back to the average.

Uses the strategy's `fast` (short "reclaim" MA) and `slow` (long-term MA) plus `reversal:` settings:

    min_discount   how far below the slow MA it must have been, e.g. 0.25 = 25% below  (default 0.25)
    lookback       ...at some point within the last N bars                              (default 60)
    trigger        what counts as "turning":
                     reclaim  close crosses back above the fast MA                      (default)
                     rsi      RSI(14) crosses up through `rsi_level` (default 30)
                     either   whichever comes first
    quality_bars   "was a good stock before the fall": slow MA N bars ago was higher than
                   it was N bars before that (a rising long-term trend). 0 = off.        (default 1 year)
    target_pct     sell when close gets back to slow MA x (1 + target_pct).  None = no target
                   (rely on `exits:` stops instead)                                     (default 0.0)

Output columns match golden_cross() so the backtest, portfolio and scan work unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import StrategyConfig
from .indicators import median_turnover, moving_average, rsi


def oversold_reversal(bars: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    p = {"min_discount": 0.25, "lookback": 60, "trigger": "reclaim", "rsi_level": 30,
         "quality_bars": 52 if cfg.timeframe == "weekly" else 250, "target_pct": 0.0}
    unknown = set(cfg.reversal) - set(p)
    if unknown:
        raise ValueError(f"{cfg.name}: unknown reversal settings {sorted(unknown)}")
    p.update(cfg.reversal)

    close = bars["Close"]
    out = pd.DataFrame(index=bars.index)
    out["fast_ma"] = moving_average(close, cfg.fast, cfg.ma_type)
    out["slow_ma"] = moving_average(close, cfg.slow, cfg.ma_type)
    out["discount"] = close / out["slow_ma"] - 1
    out["rsi"] = rsi(close, 14)

    was_deep = out["discount"].rolling(int(p["lookback"]), min_periods=1).min() <= -float(p["min_discount"])
    tgt = p["target_pct"]
    still_below = out["discount"] < min(0.0, float(tgt)) if tgt is not None else out["discount"] < 0

    reclaim = (close > out["fast_ma"]) & (close.shift(1) <= out["fast_ma"].shift(1))
    rsi_up = (out["rsi"] > p["rsi_level"]) & (out["rsi"].shift(1) <= p["rsi_level"])
    trig = {"reclaim": reclaim, "rsi": rsi_up, "either": reclaim | rsi_up}.get(p["trigger"])
    if trig is None:
        raise ValueError(f"{cfg.name}: reversal.trigger must be reclaim, rsi or either")

    q = int(p["quality_bars"] or 0)
    if q > 0:
        quality = out["slow_ma"].shift(q) > out["slow_ma"].shift(2 * q)
    else:
        quality = pd.Series(True, index=bars.index)

    bar_days = 5.0 if cfg.timeframe == "weekly" else 1.0
    window = 4 if cfg.timeframe == "weekly" else 20
    out["turnover"] = median_turnover(bars, window=window, bar_days=bar_days)
    liquid = out["turnover"] >= cfg.min_turnover if cfg.min_turnover > 0 else pd.Series(True, index=bars.index)

    setup = (was_deep & still_below & quality).fillna(False)
    entry = (setup & trig & liquid).fillna(False)

    # columns shared with golden_cross (so filters, portfolio and scan work unchanged)
    out["state"] = np.where(setup, 1, 0)
    out["cross"] = np.where(entry, 1, 0)
    out["up_ok"], out["down_ok"], out["liquid"] = setup, False, liquid
    out["long_entry"] = entry
    if tgt is not None:  # first close back at/above the target (an event, so the scan alerts once)
        at = (close >= out["slow_ma"] * (1 + float(tgt))).fillna(False)
        out["long_exit"] = at & ~at.shift(1, fill_value=False)
    else:
        out["long_exit"] = False
    out["short_entry"] = False
    out["short_exit"] = False
    return out
