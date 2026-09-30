"""Trade-by-trade simulation for one ticker: enter on a signal, exit on the opposite cross.

Signals are acted on at the NEXT bar's open, with slippage and commission on both sides.
Each trade is a fixed dollar size (config: portfolio.trade_size). A trade still open at
the end of the data is marked to the last close and flagged open=True.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Costs
from .exits import risk_exit


def simulate_trades(ticker: str, bars: pd.DataFrame, sig: pd.DataFrame, costs: Costs,
                    trade_size: float = 10000.0, allow_short: bool = False,
                    exits: dict | None = None) -> pd.DataFrame:
    exits = exits or {}
    opens, closes = bars["Open"].to_numpy(), bars["Close"].to_numpy()
    dates = bars.index
    le, lx = sig["long_entry"].to_numpy(), sig["long_exit"].to_numpy()
    se, sx = sig["short_entry"].to_numpy(), sig["short_exit"].to_numpy()

    trades = []
    pos = 0          # +1 long, -1 short, 0 flat
    entry_i = None
    entry_px = shares = peak = 0.0
    reason = ""

    def close_trade(exit_i: int, exit_px: float, is_open: bool):
        gross = pos * shares * (exit_px - entry_px)
        comm = costs.commission(shares * entry_px) + (0 if is_open else costs.commission(shares * exit_px))
        net = gross - comm
        trades.append({
            "ticker": ticker, "side": "long" if pos == 1 else "short",
            "signal_date": dates[entry_i - 1], "entry_date": dates[entry_i], "entry_price": entry_px,
            "exit_date": dates[exit_i], "exit_price": exit_px, "bars_held": exit_i - entry_i,
            "shares": shares, "pnl": net, "ret": net / (shares * entry_px), "open": is_open,
            "exit_reason": "still open" if is_open else reason,
        })

    for i in range(len(bars) - 1):
        nxt = i + 1
        px = opens[nxt]
        if not np.isfinite(px) or px <= 0:
            continue
        risk = None
        if pos == 1 and i >= entry_i:
            peak = max(peak, closes[i])
            risk = risk_exit(closes[i], entry_px, peak, i - entry_i, exits) if exits else None
        # exits first, so a cross can close one side and open the other on the same bar
        if pos == 1 and (lx[i] or risk):
            reason = "signal" if lx[i] else risk
            close_trade(nxt, px * (1 - costs.slippage_pct), False)
            pos = 0
        elif pos == -1 and sx[i]:
            reason = "signal"
            close_trade(nxt, px * (1 + costs.slippage_pct), False)
            pos = 0
        if pos == 0:
            if le[i]:
                pos, entry_i = 1, nxt
                entry_px = px * (1 + costs.slippage_pct)
            elif allow_short and se[i]:
                pos, entry_i = -1, nxt
                entry_px = px * (1 - costs.slippage_pct)
            if pos != 0:
                shares = trade_size / entry_px
                peak = 0.0

    if pos != 0:
        close_trade(len(bars) - 1, closes[-1], True)
    return pd.DataFrame(trades)


def summarise_trades(trades: pd.DataFrame, split_date: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    split = pd.Timestamp(split_date)
    closed = trades[~trades["open"]]
    periods = {"all": closed,
               f"train (<{split.date()})": closed[closed["entry_date"] < split],
               f"test (>={split.date()})": closed[closed["entry_date"] >= split]}
    rows = []
    for period, t in periods.items():
        for side in sorted(t["side"].unique()) or ["long"]:
            s = t[t["side"] == side]
            if s.empty:
                continue
            wins, losses = s.loc[s["pnl"] > 0, "pnl"].sum(), -s.loc[s["pnl"] < 0, "pnl"].sum()
            rows.append({
                "period": period, "side": side, "trades": len(s),
                "win_rate": (s["pnl"] > 0).mean(), "mean_ret": s["ret"].mean(), "median_ret": s["ret"].median(),
                "best": s["ret"].max(), "worst": s["ret"].min(), "avg_bars_held": s["bars_held"].mean(),
                "profit_factor": wins / losses if losses > 0 else np.inf, "total_pnl": s["pnl"].sum(),
            })
    return pd.DataFrame(rows)
