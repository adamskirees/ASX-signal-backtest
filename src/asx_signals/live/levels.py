"""Where would a position be sold? Turns a strategy's exit rules into a price you can watch.

For each open (or just-bought) position this gives the highest closing price on the NEXT bar that
would trigger an exit, and which rule that is:

  * moving-average cross (golden_cross strategies): solved exactly from today's averages, so
    "sells if close < $8.95" means a close below $8.95 tomorrow would flip the 20-day below the
    50-day. The level moves every day as the averages move.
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
from ..signals.indicators import moving_average


@dataclass
class ExitPlan:
    price: float | None     # sell if the next close is at or below this (None = no price trigger)
    rule: str               # which rule sets that price
    summary: str            # all the exit rules in plain English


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
    levels: list[tuple[float, str]] = []
    if cfg.kind == "golden_cross":
        lvl = cross_level(bars["Close"], cfg.fast, cfg.slow, cfg.ma_type)
        if lvl is not None:
            levels.append((lvl, _ma_label(cfg)))
    ex = cfg.exits or {}
    if ex.get("stop_loss_pct") and entry_price:
        levels.append((entry_price * (1 - ex["stop_loss_pct"]), "stop loss"))
    if ex.get("trailing_stop_pct"):
        since = bars["Close"]
        if entry_date is not None:
            since = since[since.index > pd.Timestamp(entry_date)]
        if len(since):
            levels.append((float(since.max()) * (1 - ex["trailing_stop_pct"]), "trailing stop"))
    if not levels:
        note = ""
        if cfg.kind == "golden_cross" and len(bars) > cfg.slow:
            unit = "week" if cfg.timeframe == "weekly" else "day"
            note = f"{_ma_label(cfg)} can't happen next {unit} (averages too far apart)"
        return ExitPlan(None, note, summary(cfg))
    price, rule = max(levels, key=lambda x: x[0])
    return ExitPlan(price, rule, summary(cfg))
