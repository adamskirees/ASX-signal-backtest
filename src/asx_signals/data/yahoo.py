"""Download daily OHLCV from Yahoo Finance.

Raw (unadjusted) prices plus 'AdjClose' are stored, so dividend/split adjustment can be
re-applied consistently later (see bars.adjust).
"""
from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = ["Open", "High", "Low", "Close", "AdjClose", "Volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"Adj Close": "AdjClose"})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    df = df[COLUMNS].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def download_daily(tickers: list[str], start: str | None = None, period: str | None = None) -> dict[str, pd.DataFrame]:
    """Download daily bars for many tickers in one call. Returns {ticker: DataFrame}; empty tickers omitted."""
    import yfinance as yf  # imported lazily so the rest of the package works without it

    if not tickers:
        return {}
    kwargs = dict(interval="1d", auto_adjust=False, actions=False, group_by="ticker",
                  threads=True, progress=False)
    if start:
        kwargs["start"] = start
    else:
        kwargs["period"] = period or "max"
    raw = yf.download(tickers, **kwargs)

    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if t not in raw.columns.get_level_values(0):
                    continue
                df = raw[t]
            else:
                df = raw
            df = _clean(df)
            if not df.empty:
                out[t] = df
        except Exception as e:  # one bad ticker shouldn't stop the batch
            log.warning("skipping %s: %s", t, e)
    return out
