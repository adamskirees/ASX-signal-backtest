"""Portfolio simulation: one pot of cash, a fixed number of slots, every ticker competing for them.

Rules (per bar, in time order):
  1. At the bar's open, fill orders from the previous bar's signals:
       exits first (death cross, or a stop/time exit from `exits`), then entries (golden cross) while a slot and the cash are free.
       When more stocks signal than there are free slots, the best ranking score wins (ranking.py;
       by default 6-month momentum);
       the rest are counted as "skipped".
  2. At the bar's close, value every position (mark to market) and record equity.
  3. Read this bar's signals; they become orders for the next bar's open.

Positions are a fixed dollar size (portfolio.trade_size) unless sizing="equal_weight", which
sizes each new position at equity / max_positions so profits compound, or sizing="risk": the
equal-weight size scaled by (typical volatility / this stock's volatility), so a stock that moves
twice as much as usual gets about half the money. "Typical" is the median volatility across the
universe that day, and the scale is capped to [risk_min, risk_max] (default 0.5x-2x). A stock that stops
trading for `stale_bars` bars is closed at its last price (delisting / long suspension).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Costs
from .exits import risk_exit


@dataclass
class PortfolioResult:
    equity: pd.DataFrame        # date, cash, invested, equity, positions
    trades: pd.DataFrame        # one row per completed (or still open) position
    skipped: pd.DataFrame       # entry signals that couldn't be taken (no slot / no cash)


@dataclass
class Sleeve:
    """One signal source inside the portfolio (a portfolio can run several at once).

    Each position remembers which sleeve opened it and is only closed by that sleeve's exit
    signal or stop rules. When several sleeves signal on the same bar, lower `priority` goes
    first; within a sleeve the strongest momentum goes first.
    """
    name: str
    long_entry: pd.DataFrame
    long_exit: pd.DataFrame
    exits: dict | None = None
    priority: int = 0


def simulate_portfolio(panels: dict[str, pd.DataFrame], costs: Costs, trade_size: float = 10000.0,
                       max_positions: int = 25, sizing: str = "fixed", momentum_bars: int = 26,
                       stale_bars: int = 20, initial_cash: float | None = None,
                       exits: dict | None = None, sleeves: list[Sleeve] | None = None,
                       rank_panel: pd.DataFrame | None = None, risk_bars: int = 60,
                       risk_min: float = 0.5, risk_max: float = 2.0) -> PortfolioResult:
    """`panels` must hold aligned date x ticker frames: Open, Close (and long_entry, long_exit unless
    `sleeves` is given). `rank_panel` (date x ticker, higher = better, see ranking.py) decides which
    signals get the free slots; without it, raw 6-month momentum is used."""
    opens, closes = panels["Open"], panels["Close"]
    if sleeves is None:
        sleeves = [Sleeve("main", panels["long_entry"], panels["long_exit"], exits)]
    dates, tickers = closes.index, list(closes.columns)

    def arr(df):
        return df.reindex(index=dates, columns=tickers).fillna(False).astype(bool).to_numpy()

    E = [arr(sl.long_entry) for sl in sleeves]
    X = [arr(sl.long_exit) for sl in sleeves]
    R = [sl.exits or {} for sl in sleeves]
    if rank_panel is not None:
        momentum = rank_panel.reindex(index=dates, columns=tickers)
    else:
        momentum = closes.ffill() / closes.ffill().shift(momentum_bars) - 1
    O, C, M = opens.to_numpy(), closes.to_numpy(), momentum.to_numpy()
    if sizing not in ("fixed", "equal_weight", "risk"):
        raise ValueError(f"unknown sizing {sizing!r}")
    if sizing == "risk":
        vol = closes.ffill().pct_change(fill_method=None).rolling(risk_bars, min_periods=max(10, risk_bars // 2)).std()
        V = vol.to_numpy()
        REF = vol.median(axis=1, skipna=True).to_numpy()

    cash = float(initial_cash if initial_cash is not None else trade_size * max_positions)
    pos: dict[int, dict] = {}                      # column index -> position
    last_px = np.full(len(tickers), np.nan)
    last_seen = np.full(len(tickers), -1)
    pend_exit: dict[int, str] = {}
    pend_entry: dict[int, tuple[int, pd.Timestamp]] = {}   # ticker -> (sleeve, signal date)
    eq_rows, trade_rows, skip_rows = [], [], []

    def close_position(j: int, t: int, px: float, reason: str):
        nonlocal cash
        p = pos.pop(j)
        proceeds = p["shares"] * px
        comm = costs.commission(proceeds)
        cash += proceeds - comm
        cost = p["cost"]
        trade_rows.append({"ticker": tickers[j], "sleeve": sleeves[p["sleeve"]].name,
                           "entry_date": p["entry_date"], "entry_price": p["entry_px"],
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
                close_position(j, t, o_row[j] * (1 - costs.slippage_pct), pend_exit[j])
        pend_exit = {j: r for j, r in pend_exit.items() if j in pos}
        # 1b. stale positions (stopped trading)
        for j in [j for j in pos if t - last_seen[j] > stale_bars]:
            close_position(j, t, last_px[j], "stopped trading")
            pend_exit.pop(j, None)

        # 1c. entries at today's open: sleeve priority, then best score (yesterday's, so no look-ahead)
        if pend_entry:
            equity_now = cash + sum(p["shares"] * last_px[j] for j, p in pos.items())
            base = trade_size if sizing == "fixed" else equity_now / max_positions

            def rank(j):
                m = M[t - 1, j] if t else 0.0
                return (sleeves[pend_entry[j][0]].priority, -np.nan_to_num(m, nan=-np.inf))
            for j in sorted(pend_entry, key=rank):
                k, sig_date = pend_entry[j]
                if j in pos or not (np.isfinite(o_row[j]) and o_row[j] > 0):
                    continue
                px = o_row[j] * (1 + costs.slippage_pct)
                size = base
                if sizing == "risk" and t:
                    v, ref = V[t - 1, j], REF[t - 1]
                    if np.isfinite(v) and v > 0 and np.isfinite(ref):
                        size = base * float(np.clip(ref / v, risk_min, risk_max))
                comm = costs.commission(size)
                reason = None
                if len(pos) >= max_positions:
                    reason = "no free slot"
                elif cash < size + comm:
                    if sizing == "risk" and cash - costs.commission(cash) >= 0.25 * base:
                        size = cash - costs.commission(cash)   # take what's left rather than nothing
                        comm = costs.commission(size)
                    else:
                        reason = "not enough cash"
                if reason:
                    skip_rows.append({"ticker": tickers[j], "sleeve": sleeves[k].name,
                                      "signal_date": sig_date, "reason": reason})
                    continue
                shares = size / px
                cash -= size + comm
                pos[j] = {"shares": shares, "entry_px": px, "entry_t": t, "entry_date": dates[t],
                          "cost": size + comm, "peak": 0.0, "sleeve": k}
            pend_entry = {}

        # 2. mark to market at the close
        invested = sum(p["shares"] * last_px[j] for j, p in pos.items())
        eq_rows.append({"date": dates[t], "cash": cash, "invested": invested,
                        "equity": cash + invested, "positions": len(pos)})

        # 3. today's signals -> tomorrow's orders
        for j, p in pos.items():
            k = p["sleeve"]
            if X[k][t, j]:
                pend_exit[j] = "signal"
            elif R[k] and traded[j]:
                p["peak"] = max(p["peak"], c_row[j])
                why = risk_exit(c_row[j], p["entry_px"], p["peak"], t - p["entry_t"], R[k])
                if why:
                    pend_exit[j] = why
        for k in sorted(range(len(sleeves)), key=lambda k: sleeves[k].priority, reverse=True):
            for j in np.flatnonzero(E[k][t]):   # higher-priority sleeves overwrite lower ones
                if j not in pos:
                    pend_entry[j] = (k, dates[t])

    for j, p in pos.items():  # still open at the end: mark to last close
        value = p["shares"] * last_px[j]
        trade_rows.append({"ticker": tickers[j], "sleeve": sleeves[p["sleeve"]].name,
                           "entry_date": p["entry_date"], "entry_price": p["entry_px"],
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
