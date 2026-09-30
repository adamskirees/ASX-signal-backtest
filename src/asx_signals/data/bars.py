"""Turn stored daily data into analysis-ready bars (adjusted, daily or weekly, completed only)."""
from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

ASX_TZ = ZoneInfo("Australia/Sydney")
ASX_DATA_READY = time(17, 0)  # treat today's daily bar as final after 5pm Sydney time


def adjust(daily: pd.DataFrame) -> pd.DataFrame:
    """Dividend- and split-adjust OHLC using AdjClose/Close. Returns Open/High/Low/Close/Volume."""
    out = daily[["Open", "High", "Low", "Close", "Volume"]].astype(float).copy()
    if "AdjClose" in daily.columns:
        factor = (daily["AdjClose"] / daily["Close"]).fillna(1.0)
        for c in ("Open", "High", "Low", "Close"):
            out[c] = out[c] * factor
    return out


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV to weekly bars labelled by the week's Friday."""
    w = daily.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                     "Close": "last", "Volume": "sum"})
    w = w.dropna(subset=["Close"])
    w["Days"] = daily["Close"].resample("W-FRI").count().reindex(w.index)
    return w


def default_as_of(now: datetime | None = None) -> pd.Timestamp:
    """Last date whose daily bar can be trusted as final."""
    now = (now or datetime.now(ASX_TZ)).astimezone(ASX_TZ)
    d = pd.Timestamp(now.date())
    return d if now.time() >= ASX_DATA_READY else d - pd.Timedelta(days=1)


def make_bars(daily: pd.DataFrame, timeframe: str, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Adjusted bars for the timeframe, containing only bars that were complete as of `as_of`.

    A weekly bar is complete once its Friday has passed (so a Saturday run uses this week's bar,
    while a Wednesday run ignores the half-finished current week).
    """
    bars = adjust(daily)
    if as_of is not None:
        bars = bars[bars.index <= as_of]
    if timeframe == "daily":
        return bars
    if timeframe == "weekly":
        w = to_weekly(bars)
        if as_of is not None:
            w = w[w.index <= as_of]
        return w
    raise ValueError(f"unknown timeframe {timeframe}")
