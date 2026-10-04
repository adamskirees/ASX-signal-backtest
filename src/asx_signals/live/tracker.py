"""Live signal log: every signal the daily scan sends is appended to a CSV.

The log doubles as a paper portfolio. A BUY opens a position for that strategy; the next SELL
for the same ticker and strategy closes it. That lets the scan:
  * only send SELL alerts for stocks you were actually told to buy (not every death cross), and
  * apply a strategy's stop-loss / trailing-stop / time-limit exits, using the logged entry price.

Columns:
  logged_at   when the scan ran (UTC)
  bar_date    the completed bar the signal is based on (act at the next open)
  strategy    strategy name from config/strategies.yaml
  ticker
  action      BUY | SELL | BUY_FILTERED (a cross the filters blocked) | BUY_SKIPPED (ranked below the
              free slots, so the backtest would not have bought it). Only BUY/SELL change positions.
  price       close of the signal bar (a reference, not a fill price)
  reason      e.g. "signal", "stop loss", "trailing stop", "time limit", or the filters that failed.
              A BUY whose reason starts with "seeded" was copied from the backtest's open positions
              (see `seed`), not sent live; the track record marks it origin="seeded".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["logged_at", "bar_date", "strategy", "ticker", "action", "price", "reason"]


def load_log(path: Path | str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    log = pd.read_csv(p, parse_dates=["bar_date"])
    return log[COLUMNS]


def open_positions(log: pd.DataFrame, strategy: str) -> dict[str, dict]:
    """ticker -> {"entry_date", "entry_price"} for positions opened by BUY and not yet SELL-ed."""
    held: dict[str, dict] = {}
    rows = log[(log["strategy"] == strategy) & log["action"].isin(["BUY", "SELL"])].sort_values(
        ["bar_date", "logged_at"], kind="stable")
    for _, r in rows.iterrows():
        if r["action"] == "BUY":
            held.setdefault(r["ticker"], {"entry_date": pd.Timestamp(r["bar_date"]), "entry_price": float(r["price"])})
        else:
            held.pop(r["ticker"], None)
    return held


def append(path: Path | str, rows: list[dict]) -> int:
    """Append rows, skipping any already logged (same bar_date/strategy/ticker/action). Returns rows added."""
    log = load_log(path)
    if not rows:
        return 0
    new = pd.DataFrame(rows, columns=COLUMNS)
    new["bar_date"] = pd.to_datetime(new["bar_date"])
    key = ["bar_date", "strategy", "ticker", "action"]
    if not log.empty:
        seen = set(map(tuple, log[key].astype(str).values))
        new = new[[tuple(x) not in seen for x in new[key].astype(str).values]]
    if new.empty:
        return 0
    out = pd.concat([log, new], ignore_index=True) if not log.empty else new
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, date_format="%Y-%m-%d")
    return len(new)


def track_record(log: pd.DataFrame, last_close: dict[str, float], bench_close: pd.Series | None = None) -> pd.DataFrame:
    """One row per paper position (closed or still open) with its return, and the index over the same dates."""
    rows = []
    for strat in log["strategy"].unique():
        s = log[(log["strategy"] == strat) & log["action"].isin(["BUY", "SELL"])].sort_values(
            ["bar_date", "logged_at"], kind="stable")
        opened: dict[str, pd.Series] = {}
        for _, r in s.iterrows():
            if r["action"] == "BUY" and r["ticker"] not in opened:
                opened[r["ticker"]] = r
            elif r["action"] == "SELL" and r["ticker"] in opened:
                b = opened.pop(r["ticker"])
                rows.append(_row(strat, b, r["bar_date"], float(r["price"]), r["reason"], False, bench_close))
        for t, b in opened.items():
            px = last_close.get(t, float("nan"))  # no price -> still listed, return left blank
            end = bench_close.index[-1] if bench_close is not None and len(bench_close) else pd.NaT
            rows.append(_row(strat, b, end, px, "still open", True, bench_close))
    return pd.DataFrame(rows)


def _row(strat, buy, exit_date, exit_px, reason, is_open, bench):
    ret = exit_px / float(buy["price"]) - 1
    idx_ret = float("nan")
    if bench is not None and len(bench) and pd.notna(exit_date):
        b = bench.sort_index()
        start = b[:pd.Timestamp(buy["bar_date"])]
        end = b[:pd.Timestamp(exit_date)]
        if len(start) and len(end):
            idx_ret = end.iloc[-1] / start.iloc[-1] - 1
    return {"strategy": strat, "ticker": buy["ticker"], "entry_date": pd.Timestamp(buy["bar_date"]).date(),
            "entry_price": float(buy["price"]), "exit_date": pd.Timestamp(exit_date).date() if pd.notna(exit_date) else None,
            "exit_price": exit_px, "return": ret, "index_return": idx_ret, "vs_index": ret - idx_ret,
            "status": "open" if is_open else "closed", "exit_reason": reason, "origin": origin(buy)}


def origin(buy_row) -> str:
    return "seeded" if str(buy_row.get("reason", "")).startswith("seeded") else "live"


def seed_rows(log: pd.DataFrame, strategy: str, portfolio_trades: pd.DataFrame, trades: pd.DataFrame | None,
              max_positions: int, logged_at: str) -> tuple[list[dict], list[str]]:
    """BUY rows that copy the backtest portfolio's still-open positions into the live paper portfolio.

    Positions already open in the log are left alone, and the strategy's slot limit is respected
    (the longest-held backtest positions are kept first). bar_date is the signal date and price
    is the backtest fill (next open, dividend-adjusted). Returns (rows, notes)."""
    held = open_positions(log, strategy)
    if portfolio_trades is None or portfolio_trades.empty:
        return [], [f"{strategy}: no backtest positions"]
    pt = portfolio_trades[portfolio_trades["open"].astype(str).str.lower() == "true"].copy()
    pt["entry_date"] = pd.to_datetime(pt["entry_date"])
    pt = pt.sort_values("entry_date")
    sig_date = {}
    if trades is not None and not trades.empty:
        tr = trades.copy()
        tr["entry_date"] = pd.to_datetime(tr["entry_date"])
        sig_date = {(r.ticker, r.entry_date): pd.Timestamp(r.signal_date) for r in tr.itertuples()}
    rows, notes, free = [], [], max_positions - len(held)
    for r in pt.itertuples():
        if r.ticker in held:
            notes.append(f"{strategy}: {r.ticker} already held live - kept as is")
            continue
        if free <= 0:
            notes.append(f"{strategy}: {r.ticker} not seeded - all {max_positions} slots used")
            continue
        sd = sig_date.get((r.ticker, r.entry_date), r.entry_date - pd.offsets.BDay())
        rows.append({"logged_at": logged_at, "bar_date": sd, "strategy": strategy, "ticker": r.ticker,
                     "action": "BUY", "price": round(float(r.entry_price), 4),
                     "reason": f"seeded from backtest (filled {r.entry_date.date()})"})
        free -= 1
    return rows, notes
