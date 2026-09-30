"""Event study: what happened after every signal?

For each entry signal on bar i, we buy at bar i+1's open and measure the return to the
close of bar i+h for each horizon h (so h=52 on weekly bars ~ 1 year). The same window
on the benchmark gives an excess return. Pooling every signal across the whole universe
gives far more samples than a single stock's handful of trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def forward_returns(ticker: str, bars: pd.DataFrame, entries: pd.Series, horizons: list[int],
                    benchmark: pd.DataFrame | None = None, direction: int = 1) -> pd.DataFrame:
    idx = np.flatnonzero(entries.reindex(bars.index, fill_value=False).to_numpy())
    opens, closes = bars["Open"].to_numpy(), bars["Close"].to_numpy()
    dates = bars.index
    if benchmark is not None:
        b_open = benchmark["Open"].reindex(dates, method="ffill").to_numpy()
        b_close = benchmark["Close"].reindex(dates, method="ffill").to_numpy()

    rows = []
    for i in idx:
        if i + 1 >= len(bars):
            continue  # signal on the latest bar: not tradable yet
        entry = opens[i + 1]
        row = {"ticker": ticker, "signal_date": dates[i], "entry_date": dates[i + 1],
               "entry_price": entry, "direction": direction}
        for h in horizons:
            j = i + h
            if j < len(bars) and entry > 0:
                r = direction * (closes[j] / entry - 1)
                row[f"ret_{h}"] = r
                if benchmark is not None and b_open[i + 1] > 0:
                    row[f"excess_{h}"] = r - direction * (b_close[j] / b_open[i + 1] - 1)
            else:
                row[f"ret_{h}"] = np.nan
                if benchmark is not None:
                    row[f"excess_{h}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_events(events: pd.DataFrame, horizons: list[int], split_date: str) -> pd.DataFrame:
    """Per horizon and period (all / train / test): count, mean, median, hit rate, excess."""
    if events.empty:
        return pd.DataFrame()
    split = pd.Timestamp(split_date)
    periods = {"all": events,
               f"train (<{split.date()})": events[events["signal_date"] < split],
               f"test (>={split.date()})": events[events["signal_date"] >= split]}
    rows = []
    for period, ev in periods.items():
        for h in horizons:
            r = ev[f"ret_{h}"].dropna()
            row = {"period": period, "horizon": h, "signals": len(r),
                   "mean_ret": r.mean(), "median_ret": r.median(), "hit_rate": (r > 0).mean() if len(r) else np.nan}
            if f"excess_{h}" in ev:
                x = ev[f"excess_{h}"].dropna()
                row["mean_excess"] = x.mean()
                row["beat_index_rate"] = (x > 0).mean() if len(x) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
