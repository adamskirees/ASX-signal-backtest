"""Portfolio simulation: one pot of cash, a fixed number of slots, every ticker competing for them.

Rules (per bar, in time order):
  1. At the bar's open, fill orders from the previous bar's signals:
       exits first (death cross), then entries (golden cross) while a slot and the cash are free.
       When more stocks signal than there are free slots, the strongest 6-month momentum wins;
       the rest are counted as "skipped".
  2. At the bar's close, value every position (mark to market) and record equity.
  3. Read this bar's signals; they become orders for the next bar's open.

Positions are a fixed dollar size (portfolio.trade_size) unless sizing="equal_weight", which
sizes each new position at equity / max_positions so profits compound. A stock that stops
trading for `stale_bars` bars is closed at its last price (delisting / long suspension).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Costs


@dataclass
class PortfolioResult:
    equity: pd.DataFrame        # date, cash, invested, equity, positions
    trades: pd.DataFrame        # one row per completed (or still open) position
    skipped: pd.DataFrame       # entry signals that couldn't be taken (no slot / no cash)


def simulate_portfolio(panels: dict[str, pd.DataFrame], costs: Costs, trade_size: float = 10000.0,
                       max_positions: int = 25, sizing: str = "fixed", momentum_bars: int = 26,
                       stale_bars: int = 20, initial_cash: float | None = None) -> PortfolioResult:
    """`panels` must hold aligned date x ticker frames: Open, Close, long_entry, long_exit."""
    opens, closes = panels["Open"], panels["Close"]
    entries = panels["long_entry"].fillna(False).astype(bool)
    exits = panels["long_exit"].fillna(False).astype(bool)
    momentum = closes.ffill() / closes.ffill().shift(momentum_bars) - 1
    dates, tickers = closes.index, list(closes.columns)
    O, C = opens.to_numpy(), closes.to_numpy()
    E, X, M = entries.to_numpy(), exits.to_numpy(), momentum.to_numpy()

    cash = float(initial_cash if initial_cash is not None else trade_size * max_positions)
    pos: dict[int, dict] = {}                      # column index -> position
    last_px = np.full(len(tickers), np.nan)
    last_seen = np.full(len(tickers), -1)
    pend_exit: set[int] = set()
    pend_entry: list[int] = []
    pend_entry_date: dict[int, pd.Timestamp] = {}
    eq_rows, trade_rows, skip_rows = [], [], []

    def close_position(j: int, t: int, px: float, reason: str):
        nonlocal cash
        p = pos.pop(j)
        proceeds = p["shares"] * px
        comm = costs.commission(proceeds)
        cash += proceeds - comm
        cost = p["cost"]
        trade_rows.append({"ticker": tickers[j], "entry_date": p["entry_date"], "entry_price": p["entry_px"],
                           "exit_date": dates[t], "exit_price": px, "bars_held": t - p["entry_t"],
                           "pnl": proceeds - comm - cost, "ret": (proceeds - comm) / cost - 1,
                           "exit_reason": reason, "open": False})

    for t in range(len(dates)):
        o_row, c_row = O[t], C[t]
        traded = np.isfinite(c_row)
        last_px[traded] = c_row[traded]
        last_seen[traded] = t

        # 1a. exits at today's open
        for j in sorted(pend_exit):
            if j in pos and np.isfinite(o_row[j]) and o_row[j] > 0:
                close_position(j, t, o_row[j] * (1 - costs.slippage_pct), "death cross")
                pend_exit.discard(j)
        # 1b. stale positions (stopped trading)
        for j in [j for j in pos if t - last_seen[j] > stale_bars]:
            close_position(j, t, last_px[j], "stopped trading")
            pend_exit.discard(j)

        # 1c. entries at today's open, strongest momentum first
        if pend_entry:
            equity_now = cash + sum(p["shares"] * last_px[j] for j, p in pos.items())
            size = trade_size if sizing == "fixed" else equity_now / max_positions
            ranked = sorted(set(pend_entry), key=lambda j: -np.nan_to_num(M[t - 1, j] if t else 0, nan=-np.inf))
            for j in ranked:
                if j in pos or not (np.isfinite(o_row[j]) and o_row[j] > 0):
                    continue
                px = o_row[j] * (1 + costs.slippage_pct)
                comm = costs.commission(size)
                reason = None
                if len(pos) >= max_positions:
                    reason = "no free slot"
                elif cash < size + comm:
                    reason = "not enough cash"
                if reason:
                    skip_rows.append({"ticker": tickers[j], "signal_date": pend_entry_date[j], "reason": reason})
                    continue
                shares = size / px
                cash -= size + comm
                pos[j] = {"shares": shares, "entry_px": px, "entry_t": t, "entry_date": dates[t], "cost": size + comm}
            pend_entry, pend_entry_date = [], {}

        # 2. mark to market at the close
        invested = sum(p["shares"] * last_px[j] for j, p in pos.items())
        eq_rows.append({"date": dates[t], "cash": cash, "invested": invested,
                        "equity": cash + invested, "positions": len(pos)})

        # 3. today's signals -> tomorrow's orders
        for j in np.flatnonzero(X[t]):
            if j in pos:
                pend_exit.add(j)
        for j in np.flatnonzero(E[t]):
            if j not in pos:
                pend_entry.append(j)
                pend_entry_date[j] = dates[t]

    for j, p in pos.items():  # still open at the end: mark to last close
        value = p["shares"] * last_px[j]
        trade_rows.append({"ticker": tickers[j], "entry_date": p["entry_date"], "entry_price": p["entry_px"],
                           "exit_date": dates[-1], "exit_price": last_px[j], "bars_held": len(dates) - 1 - p["entry_t"],
                           "pnl": value - p["cost"], "ret": value / p["cost"] - 1, "exit_reason": "still open",
                           "open": True})

    return PortfolioResult(pd.DataFrame(eq_rows).set_index("date"), pd.DataFrame(trade_rows), pd.DataFrame(skip_rows))


def _stats(equity: pd.Series, periods_per_year: float) -> dict:
    equity = equity.dropna()
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return {}
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    rets = equity.pct_change().dropna()
    dd = equity / equity.cummax() - 1
    vol = rets.std() * np.sqrt(periods_per_year)
    return {"start": equity.index[0].date(), "end": equity.index[-1].date(),
            "total_return": equity.iloc[-1] / equity.iloc[0] - 1,
            "cagr": (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan,
            "max_drawdown": dd.min(), "volatility": vol,
            "sharpe": rets.mean() * periods_per_year / vol if vol > 0 else np.nan}


def summarise_portfolio(res: PortfolioResult, benchmark_close: pd.Series | None, split_date: str,
                        timeframe: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary by period for strategy vs benchmark, calendar-year returns)."""
    ppy = 52 if timeframe == "weekly" else 252
    eq = res.equity["equity"]
    bench = benchmark_close.reindex(eq.index).ffill() if benchmark_close is not None else None
    split = pd.Timestamp(split_date)
    periods = {"all": (None, None), f"train (<{split.date()})": (None, split), f"test (>={split.date()})": (split, None)}

    rows = []
    for name, (a, b) in periods.items():
        mask = pd.Series(True, index=eq.index)
        if a is not None:
            mask &= eq.index >= a
        if b is not None:
            mask &= eq.index < b
        seg = eq[mask]
        if len(seg) < 2:
            continue
        s = _stats(seg, ppy)
        s.update({"period": name, "series": "strategy",
                  "avg_positions": res.equity.loc[mask, "positions"].mean(),
                  "avg_invested_pct": (res.equity.loc[mask, "invested"] / seg).mean()})
        rows.append(s)
        if bench is not None:
            bs = _stats(bench[mask], ppy)
            if bs:
                bs.update({"period": name, "series": "benchmark"})
                rows.append(bs)
    summary = pd.DataFrame(rows)
    front = ["period", "series", "start", "end", "cagr", "total_return", "max_drawdown", "volatility", "sharpe"]
    summary = summary[[c for c in front if c in summary] + [c for c in summary if c not in front]]

    yearly = pd.DataFrame({"strategy": eq.resample("YE").last().pct_change()})
    first_year = eq.index[0].year
    yearly.loc[yearly.index.year == first_year, "strategy"] = eq[eq.index.year == first_year].iloc[-1] / eq.iloc[0] - 1
    if bench is not None:
        by = bench.resample("YE").last()
        yearly["benchmark"] = by.pct_change()
        yearly.loc[yearly.index.year == first_year, "benchmark"] = by.iloc[0] / bench.dropna().iloc[0] - 1
        yearly["difference"] = yearly["strategy"] - yearly["benchmark"]
    yearly.index = yearly.index.year
    yearly.index.name = "year"
    return summary, yearly
