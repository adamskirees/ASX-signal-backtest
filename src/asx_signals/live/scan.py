"""Live scan: which tickers signalled on the most recent completed bar?

Without a position list, every buy and sell signal is reported. With `held` (open paper
positions from the signal log, see tracker.py), BUYs skip stocks already held, and SELLs are
only sent for held stocks: on the strategy's exit signal, or on its stop-loss / trailing-stop /
time-limit rules using the logged entry price.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..backtest.exits import risk_exit
from ..config import StrategyConfig
from ..data.store import DataStore
from ..signals.strategy import build_signals


@dataclass
class Alert:
    ticker: str
    strategy: str
    action: str       # "BUY" | "SELL" | "SHORT" | "COVER"
    bar_date: pd.Timestamp
    close: float
    fast_ma: float
    slow_ma: float
    filtered_out: bool = False  # signal happened but entry filters failed
    failed: tuple[str, ...] = ()  # which filters failed
    reason: str = "signal"      # for SELLs: signal / stop loss / trailing stop / time limit
    entry_price: float | None = None
    rank: int | None = None         # BUYs: 1 = best score today
    score: float | None = None      # 0..1, see ranking.py
    momentum: float | None = None   # 6-month return
    fundamentals: float | None = None
    skipped: bool = False           # BUY ranked below the free slots: the backtest would not take it

    def line(self) -> str:
        if self.filtered_out:
            return f"{self.ticker} (blocked by {', '.join(self.failed) or 'filters'})"
        if self.action == "BUY" and self.score is not None:
            parts = [f"score {self.score:.2f}"]
            if self.momentum is not None and self.momentum == self.momentum:
                parts.append(f"6m {self.momentum:+.0%}")
            if self.fundamentals is not None and self.fundamentals == self.fundamentals:
                parts.append(f"fund {self.fundamentals:g}")
            tag = "  [no free slot]" if self.skipped else ""
            return f"#{self.rank} BUY {self.ticker:<7} {self.close:>8.3f}  {', '.join(parts)}{tag}"
        extra = ""
        if self.action == "SELL" and self.entry_price:
            extra = f"  {self.close / self.entry_price - 1:+.1%} since signal"
            if self.reason != "signal":
                extra += f"  [{self.reason}]"
        return f"{self.action:<4} {self.ticker:<7} {self.close:>8.3f}{extra}"


def scan(store: DataStore, tickers: list[str], cfg: StrategyConfig, as_of: pd.Timestamp,
         max_age_days: int = 7, benchmark: str | None = None,
         held: dict[str, dict] | None = None,
         closes: dict[str, pd.Series] | None = None) -> tuple[list[Alert], pd.Timestamp | None]:
    """Return alerts on each ticker's latest completed bar, plus the bar date scanned.
    If `closes` is a dict, every ticker's close series is collected into it (for ranking)."""
    alerts: list[Alert] = []
    latest: pd.Timestamp | None = None
    bench_daily = store.load(benchmark) if benchmark else None
    universe = list(dict.fromkeys(list(tickers) + list(held or {})))
    for t in universe:
        daily = store.load(t)
        if daily is None or daily.empty:
            continue
        bars, sig = build_signals(daily, cfg, as_of, bench_daily)
        if closes is not None:
            closes[t] = bars["Close"]
        if len(bars) < cfg.slow + 2 or (as_of - bars.index[-1]).days > max_age_days:
            continue  # not enough history, or stale (suspended/delisted)
        last = sig.iloc[-1]
        d = bars.index[-1]
        latest = d if latest is None else max(latest, d)
        close = float(bars["Close"].iloc[-1])
        base = dict(ticker=t, strategy=cfg.name, bar_date=d, close=close,
                    fast_ma=float(last["fast_ma"]), slow_ma=float(last["slow_ma"]))
        failed = tuple(c[2:] for c in sig.columns if c.startswith("f_") and not last[c])

        if held is not None:
            if t in held:
                pos = held[t]
                reason = "signal" if last["long_exit"] else None
                if reason is None and cfg.exits:
                    since = bars.loc[bars.index > pos["entry_date"], "Close"]
                    if len(since):
                        reason = risk_exit(close, pos["entry_price"], float(since.max()), len(since), cfg.exits)
                if reason:
                    alerts.append(Alert(action="SELL", reason=reason, entry_price=pos["entry_price"], **base))
            elif last["long_entry"]:
                alerts.append(Alert(action="BUY", **base))
            elif last["cross"] == 1:
                alerts.append(Alert(action="BUY", filtered_out=True, failed=failed, **base))
            continue

        # no position list: report every signal
        if last["long_entry"] or last["cross"] == 1:
            alerts.append(Alert(action="BUY", filtered_out=not last["long_entry"], failed=failed, **base))
            if cfg.allow_short and last["cross"] == 1:
                alerts.append(Alert(action="COVER", **base))
        elif last["cross"] == -1 or last["long_exit"]:
            alerts.append(Alert(action="SELL", **base))
            if cfg.allow_short:
                alerts.append(Alert(action="SHORT", filtered_out=not last["short_entry"], **base))
    order = {"BUY": 0, "SHORT": 1, "SELL": 2, "COVER": 3}
    alerts.sort(key=lambda a: (a.filtered_out, order[a.action], a.ticker))
    return alerts, latest


def rank_and_allocate(alerts: list[Alert], scores: pd.DataFrame, open_positions: int | None,
                      max_positions: int) -> list[Alert]:
    """Attach scores to BUYs, order them best first, and mark those beyond the free slots as skipped."""
    buys = [a for a in alerts if a.action == "BUY" and not a.filtered_out]
    for a in buys:
        if a.ticker in scores.index:
            r = scores.loc[a.ticker]
            a.score = float(r["score"]) if pd.notna(r["score"]) else 0.0
            a.momentum = float(r["momentum"]) if pd.notna(r["momentum"]) else None
            a.fundamentals = float(r["fundamentals"]) if pd.notna(r["fundamentals"]) else None
        else:
            a.score = 0.0
    buys.sort(key=lambda a: -a.score)
    sells = sum(a.action == "SELL" for a in alerts)
    free = None if open_positions is None else max(0, max_positions - open_positions + sells)
    for i, a in enumerate(buys, 1):
        a.rank = i
        a.skipped = free is not None and i > free
    others = [a for a in alerts if a not in buys]
    return buys + others


def format_report(cfg: StrategyConfig, alerts: list[Alert], bar_date: pd.Timestamp | None,
                  n_scanned: int, n_held: int | None = None, max_positions: int | None = None) -> tuple[str, str]:
    when = bar_date.strftime("%a %d %b %Y") if bar_date is not None else "n/a"
    live = [a for a in alerts if not a.filtered_out]
    blocked = [a for a in alerts if a.filtered_out]
    buys = sum(a.action == "BUY" and not a.skipped for a in live)
    sells = sum(a.action == "SELL" for a in live)
    title = f"{cfg.name}: {buys} buy / {sells} sell - {cfg.timeframe} bar {when}"
    lines = [a.line() for a in live] or [f"No new signals on the {cfg.timeframe} bar ending {when}."]
    if blocked:
        lines.append(f"\nCrosses blocked by filters: {', '.join(a.line() for a in blocked)}")
    lines.append(f"\n{cfg.description}")
    footer = f"{n_scanned} tickers scanned"
    if n_held is not None:
        slots = f" of {max_positions} slots" if max_positions else ""
        footer += f", {n_held - sells + buys}{slots} in use after these signals"
    lines.append(footer + ". Act at the next open.")
    return title, "\n".join(lines)
