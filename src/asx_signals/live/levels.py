"""Where would a position be sold? Turns a strategy's exit rules into a price you can watch.

For each open (or just-bought) position this gives the highest closing price that would trigger an
exit, and which rule that is:

  * moving-average cross (golden_cross strategies): solved exactly from today's averages, so
    "sells if close < $8.95" means a close below $8.95 tomorrow would flip the 20-day below the
    50-day. The level moves every day as the averages move. In a strong trend no single close can
    flip them (or only a crash could); then the level shown is the price that closing at or below
    every day for a week would trigger, plus the gap between the two averages.
  * stop loss:      entry price x (1 - stop_loss_pct)
  * trailing stop:  highest close since the signal x (1 - trailing_stop_pct)

The rule hit first as the price falls is the one with the highest level. Everything uses closes,
like the scan itself, and you act at the following open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from ..config import StrategyConfig
from ..signals.indicators import atr, moving_average


@dataclass
class ExitPlan:
    price: float | None     # sell if the close is at or below this (None = no price trigger)
    rule: str               # which rule sets that price
    summary: str            # all the exit rules in plain English
    days: int = 1           # 1 = the next close; 5 = closing at/below it every day for a week
    gap: float | None = None  # trend strategies: fast avg vs slow avg, e.g. 0.08 = 8% above

FAR = 0.10      # a next-day trend exit more than 10% away isn't useful: show the one-week level instead
WEEK = 5


def cross_level(close: pd.Series, fast: int, slow: int, ma_type: str = "sma") -> float | None:
    """Next-bar close below which the fast MA would drop under the slow MA. None if already below."""
    c = close.dropna()
    if len(c) < slow + 1 or fast >= slow:
        return None
    if ma_type == "ema":
        af, aslow = 2 / (fast + 1), 2 / (slow + 1)
        ef = float(moving_average(c, fast, "ema").iloc[-1])
        es = float(moving_average(c, slow, "ema").iloc[-1])
        if ef <= es:
            return None
        # af*P + (1-af)*ef < aslow*P + (1-aslow)*es
        level = ((1 - aslow) * es - (1 - af) * ef) / (af - aslow)
    else:
        if c.iloc[-fast:].mean() <= c.iloc[-slow:].mean():
            return None
        sf = float(c.iloc[-(fast - 1):].sum()) if fast > 1 else 0.0
        ss = float(c.iloc[-(slow - 1):].sum())
        # (sf + P) / fast < (ss + P) / slow
        level = (ss / slow - sf / fast) / (1 / fast - 1 / slow)
    return level if math.isfinite(level) and level > 0 else None


def cross_level_within(close: pd.Series, fast: int, slow: int, ma_type: str = "sma", days: int = WEEK) -> float | None:
    """Price P such that closing at P on each of the next `days` bars makes the fast MA drop under the
    slow MA by the last of them (the highest such P). Both averages are linear in the closes, so the
    fast-minus-slow gap on each future bar is a*P + b, solved exactly from P=0 and P=1."""
    c = close.dropna().astype(float).reset_index(drop=True)
    if len(c) < slow + 1 or fast >= slow:
        return None
    if moving_average(c, fast, ma_type).iloc[-1] <= moving_average(c, slow, ma_type).iloc[-1]:
        return None

    def gaps(px: float):
        ext = pd.concat([c, pd.Series([px] * days, dtype=float)], ignore_index=True)
        return (moving_average(ext, fast, ma_type) - moving_average(ext, slow, ma_type)).iloc[-days:].to_numpy()

    g0, g1 = gaps(0.0), gaps(1.0)
    levels = [-b / a for a, b in zip(g1 - g0, g0) if a > 1e-12]
    level = max(levels) if levels else None
    return level if level is not None and math.isfinite(level) and level > 0 else None


def _ma_label(cfg: StrategyConfig) -> str:
    return f"{cfg.fast}/{cfg.slow} {cfg.ma_type.upper()} cross"


def summary(cfg: StrategyConfig) -> str:
    unit = "week" if cfg.timeframe == "weekly" else "day"
    parts = []
    if cfg.kind == "golden_cross":
        parts.append(f"the {cfg.fast}-{unit} avg closes below the {cfg.slow}-{unit} avg")
        if (cfg.filters.get("weekly_trend") or {}).get("exit"):
            parts.append("the weekly trend turns down")
    elif cfg.kind == "oversold_reversal" and (cfg.reversal or {}).get("target_pct") is not None:
        parts.append(f"it gets back to the {cfg.slow}-{unit} avg")
    ex = cfg.exits or {}
    if ex.get("stop_loss_pct"):
        parts.append(f"{ex['stop_loss_pct']:.0%} stop loss")
    if ex.get("trailing_stop_pct"):
        parts.append(f"{ex['trailing_stop_pct']:.0%} trailing stop from the highest close")
    if ex.get("max_hold_bars"):
        parts.append(f"after {ex['max_hold_bars']} {unit}s")
    return "Sells when " + (", or ".join(parts) if parts else "the strategy's exit signal fires")


def exit_plan(cfg: StrategyConfig, bars: pd.DataFrame, entry_price: float,
              entry_date: pd.Timestamp | None = None) -> ExitPlan:
    """bars = the strategy's (adjusted) bars up to the latest completed one."""
    levels: list[tuple[float, str, int]] = []
    gap = None
    if cfg.kind == "golden_cross":
        close = float(bars["Close"].iloc[-1])
        f = moving_average(bars["Close"], cfg.fast, cfg.ma_type).iloc[-1]
        sl = moving_average(bars["Close"], cfg.slow, cfg.ma_type).iloc[-1]
        gap = float(f / sl - 1) if pd.notna(f) and pd.notna(sl) and sl else None
        lvl = cross_level(bars["Close"], cfg.fast, cfg.slow, cfg.ma_type)
        if lvl is not None and lvl >= close * (1 - FAR):
            levels.append((lvl, _ma_label(cfg), 1))
        else:   # too far for one day: the level that a week of closes at/below would trigger
            wk = cross_level_within(bars["Close"], cfg.fast, cfg.slow, cfg.ma_type, WEEK)
            unit = "weeks" if cfg.timeframe == "weekly" else "days"
            if wk is not None:
                levels.append((wk, f"{_ma_label(cfg)} if it closes below this {WEEK} {unit} running", WEEK))
    ex = cfg.exits or {}
    if ex.get("stop_loss_pct") and entry_price:
        levels.append((entry_price * (1 - ex["stop_loss_pct"]), "stop loss", 1))
    if ex.get("trailing_stop_pct"):
        since = bars["Close"]
        if entry_date is not None:
            since = since[since.index > pd.Timestamp(entry_date)]
        if len(since):
            levels.append((float(since.max()) * (1 - ex["trailing_stop_pct"]), "trailing stop", 1))
    if not levels:
        note = ""
        if cfg.kind == "golden_cross" and len(bars) > cfg.slow:
            unit = "week" if cfg.timeframe == "weekly" else "day"
            note = f"{_ma_label(cfg)} can't happen next {unit} (averages too far apart)"
        return ExitPlan(None, note, summary(cfg), gap=gap)
    price, rule, days = max(levels, key=lambda x: x[0])
    return ExitPlan(price, rule, summary(cfg), days=days, gap=gap)


ATR_BARS = 14
ATR_MULT = 2.0


@dataclass
class RiskLevels:
    """Two ways to read downside on a slow (weekly) trend trade, where no single price is the exit.

    slow_avg: the slow moving average. The fast average can't cross below it until price has
              come back to roughly here, so the gap is the dip you'd sit through before the exit.
    atr_stop: close - ATR_MULT x ATR(ATR_BARS): a move bigger than the stock's normal swings.
              Scales with volatility, so a jumpy miner and a steady blue chip read alike.
    """
    slow_avg: float | None
    atr_stop: float | None
    slow_label: str = ""
    atr_label: str = ""


def risk_levels(cfg: StrategyConfig, bars: pd.DataFrame) -> RiskLevels:
    unit = "w" if cfg.timeframe == "weekly" else "d"
    slow = moving_average(bars["Close"], cfg.slow, cfg.ma_type).iloc[-1] if len(bars) else float("nan")
    a = atr(bars, ATR_BARS).iloc[-1] if {"High", "Low"} <= set(bars.columns) and len(bars) else float("nan")
    close = float(bars["Close"].iloc[-1]) if len(bars) else float("nan")
    stop = close - ATR_MULT * a if pd.notna(a) else None
    return RiskLevels(
        slow_avg=float(slow) if pd.notna(slow) else None,
        atr_stop=float(stop) if stop is not None and stop > 0 else None,
        slow_label=f"{cfg.slow}{unit} avg",
        atr_label=f"{ATR_MULT:g}xATR",
    )
