"""Indicator helpers. Everything here is causal: the value at bar t uses only bars <= t."""
from __future__ import annotations

import pandas as pd


def moving_average(s: pd.Series, window: int, kind: str = "sma") -> pd.Series:
    if kind == "sma":
        return s.rolling(window, min_periods=window).mean()
    if kind == "ema":
        return s.ewm(span=window, adjust=False, min_periods=window).mean()
    raise ValueError(f"unknown moving average type {kind!r}")


def median_turnover(bars: pd.DataFrame, window: int = 20, bar_days: float = 1.0) -> pd.Series:
    """Rolling median $ turnover per bar, expressed per trading day."""
    return (bars["Close"] * bars["Volume"]).rolling(window, min_periods=window).median() / bar_days
