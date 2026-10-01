"""Entry filters that confirm a golden cross with other evidence.

All filters are optional and set per strategy under `filters:` in config/strategies.yaml:

  weekly_trend:        the slower weekly chart must agree (multi-timeframe confirmation)
      fast, slow, ma_type   weekly MAs (default 10/40 SMA)
      within_weeks          0  -> weekly fast MA is above slow MA right now
                            N  -> a weekly golden cross happened in the last N weeks ("weekly just signalled")
      exit                  true -> also sell when the weekly trend turns down (weekly death cross)
  market_trend:        only buy when the whole market is in an uptrend
      ma_weeks              benchmark weekly close must be above its N-week SMA (default 40)
      below                 true -> the opposite: only buy when the market is BELOW its average
                            (e.g. buying oversold stocks during a broad sell-off)
  relative_strength:   only buy stocks beating the market
      bars                  stock's return over the last N bars must exceed the benchmark's
  volume:              the cross must come with above-normal volume
      mult, bars            signal-bar volume >= mult x average of the previous `bars` bars
  momentum_cap:        skip "too hot" stocks: blow-off moves that often reverse
      max                   skip if the return over `bars` is above this, e.g. 3.0 = +300%
      bars                  lookback in bars (default 126 daily / 26 weekly = 6 months)
  candle:              a candlestick pattern must confirm (see signals/candles.py)
      patterns              list of pattern names, default: all bullish patterns
      within                pattern on this bar or the previous `within - 1` bars (default 3)

Entry mode (strategy `entry:`):
  cross   buy only on the bar the MAs cross, and only if every filter agrees on that bar
  state   buy on the first bar where the fast MA is above the slow MA AND every filter agrees,
          whichever became true last (e.g. the weekly trend turning up while the daily is already up)

Timing: a weekly value only becomes usable at that week's Friday close, so a daily bar on
Mon-Thu sees the PREVIOUS completed week, never the one still forming.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import StrategyConfig
from ..data.bars import to_weekly
from .indicators import moving_average

KNOWN = {"weekly_trend", "market_trend", "relative_strength", "volume", "candle", "momentum_cap"}


def align_to(index: pd.DatetimeIndex, weekly: pd.Series) -> pd.Series:
    """Carry each weekly value forward onto `index` from its Friday label onwards."""
    return weekly.reindex(index.union(weekly.index)).ffill().reindex(index)


def weekly_trend(daily_bars: pd.DataFrame, index: pd.DatetimeIndex, fast: int = 10, slow: int = 40,
                 ma_type: str = "sma", within_weeks: int = 0) -> tuple[pd.Series, pd.Series]:
    """(ok, weekly_death_cross) aligned to `index`."""
    w = to_weekly(daily_bars)
    f, s = moving_average(w["Close"], fast, ma_type), moving_average(w["Close"], slow, ma_type)
    valid = f.notna() & s.notna()
    up = (f > s) & valid
    prev_up = up.shift(1, fill_value=False)
    cross_up = up & ~prev_up & valid.shift(1, fill_value=False)
    cross_down = ~up & prev_up & valid
    if within_weeks and within_weeks > 0:
        recent = cross_up.astype(int).rolling(within_weeks, min_periods=1).max().astype(bool)
        ok_w = recent & up  # crossed recently AND still above
    else:
        ok_w = up
    ok = align_to(index, ok_w.astype(float)).fillna(0).astype(bool)
    # weekly death cross -> True only on the first bar that can see it: carry the label of the
    # most recent death-cross week forward and flag the bars where that label changes
    last_dc = align_to(index, pd.Series(w.index, index=w.index).where(cross_down))
    dc_once = last_dc.notna() & (last_dc != last_dc.shift(1))
    return ok, dc_once


def market_trend(bench_daily_bars: pd.DataFrame, index: pd.DatetimeIndex, ma_weeks: int = 40,
                 below: bool = False) -> pd.Series:
    w = to_weekly(bench_daily_bars)
    ma = moving_average(w["Close"], ma_weeks, "sma")
    ok_w = ((w["Close"] < ma) if below else (w["Close"] > ma)).where(ma.notna(), False).astype(float)
    return align_to(index, ok_w).fillna(0).astype(bool)


def relative_strength(bars: pd.DataFrame, bench_bars: pd.DataFrame, n: int) -> pd.Series:
    stock = bars["Close"] / bars["Close"].shift(n) - 1
    b = bench_bars["Close"].reindex(bars.index.union(bench_bars.index)).ffill().reindex(bars.index)
    return (stock > (b / b.shift(n) - 1)).fillna(False)


def volume_surge(bars: pd.DataFrame, mult: float = 1.5, n: int = 20) -> pd.Series:
    avg = bars["Volume"].shift(1).rolling(n, min_periods=n).mean()
    return (bars["Volume"] >= mult * avg).fillna(False)


def apply_filters(bars: pd.DataFrame, sig: pd.DataFrame, cfg: StrategyConfig, daily_bars: pd.DataFrame,
                  bench_daily_bars: pd.DataFrame | None, bench_bars: pd.DataFrame | None) -> pd.DataFrame:
    """Add f_<name> columns, gate long_entry on all of them, and add optional weekly exits."""
    unknown = set(cfg.filters) - KNOWN
    if unknown:
        raise ValueError(f"{cfg.name}: unknown filters {sorted(unknown)}; choose from {sorted(KNOWN)}")
    sig = sig.copy()
    idx = bars.index
    ok = pd.Series(True, index=idx)

    if "weekly_trend" in cfg.filters:
        p = dict(cfg.filters["weekly_trend"] or {})
        do_exit = bool(p.pop("exit", False))
        f, wk_down = weekly_trend(daily_bars, idx, **p)
        sig["f_weekly_trend"] = f
        ok &= f
        if do_exit:
            sig["long_exit"] = sig["long_exit"] | wk_down

    need_bench = {"market_trend", "relative_strength"} & set(cfg.filters)
    if need_bench and (bench_daily_bars is None or bench_bars is None):
        raise ValueError(f"{cfg.name}: filters {sorted(need_bench)} need the benchmark in the data store")
    if "market_trend" in cfg.filters:
        f = market_trend(bench_daily_bars, idx, **(cfg.filters["market_trend"] or {}))
        sig["f_market_trend"] = f
        ok &= f
    if "relative_strength" in cfg.filters:
        n = int((cfg.filters["relative_strength"] or {}).get("bars", 26 if cfg.timeframe == "weekly" else 126))
        f = relative_strength(bars, bench_bars, n)
        sig["f_relative_strength"] = f
        ok &= f
    if "volume" in cfg.filters:
        p = cfg.filters["volume"] or {}
        f = volume_surge(bars, float(p.get("mult", 1.5)), int(p.get("bars", 20)))
        sig["f_volume"] = f
        ok &= f

    if "momentum_cap" in cfg.filters:
        p = cfg.filters["momentum_cap"] or {}
        if "max" not in p:
            raise ValueError(f"{cfg.name}: momentum_cap needs max (e.g. 3.0 for +300%)")
        n = int(p.get("bars", 26 if cfg.timeframe == "weekly" else 126))
        ret = bars["Close"] / bars["Close"].shift(n) - 1
        f = ~(ret > float(p["max"]))          # not enough history yet -> allowed
        sig["f_momentum_cap"] = f
        ok &= f

    if "candle" in cfg.filters:
        from .candles import BULLISH, detect_all
        p = cfg.filters["candle"] or {}
        names = p.get("patterns") or BULLISH
        pats = detect_all(bars)
        missing = set(names) - set(pats.columns)
        if missing:
            raise ValueError(f"{cfg.name}: unknown candle patterns {sorted(missing)}")
        any_pat = pats[names].any(axis=1)
        f = any_pat.astype(int).rolling(int(p.get("within", 3)), min_periods=1).max().astype(bool)
        sig["f_candle"] = f
        ok &= f

    sig["cross_entry"] = sig["long_entry"]          # before these filters (for reporting)
    if cfg.entry == "state":
        ready = (sig["state"] == 1) & sig["up_ok"] & sig["liquid"] & ok
        sig["long_entry"] = ready & ~ready.shift(1, fill_value=False)
    else:
        sig["long_entry"] = sig["long_entry"] & ok
    return sig
