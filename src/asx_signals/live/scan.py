"""Live scan: which tickers crossed on the most recent completed bar?"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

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
    filtered_out: bool = False  # cross happened but entry filters failed
    failed: tuple[str, ...] = ()  # which filters failed

    def line(self) -> str:
        note = f" (filtered: {', '.join(self.failed) or 'weak trend/low liquidity'})" if self.filtered_out else ""
        return (f"{self.action:<5} {self.ticker:<8} close {self.close:.3f}  "
                f"fast/slow MA {self.fast_ma:.3f}/{self.slow_ma:.3f}{note}")


def scan(store: DataStore, tickers: list[str], cfg: StrategyConfig, as_of: pd.Timestamp,
         max_age_days: int = 7, benchmark: str | None = None) -> tuple[list[Alert], pd.Timestamp | None]:
    """Return alerts on each ticker's latest completed bar, plus the bar date scanned."""
    alerts: list[Alert] = []
    latest: pd.Timestamp | None = None
    bench_daily = store.load(benchmark) if benchmark else None
    for t in tickers:
        daily = store.load(t)
        if daily is None or daily.empty:
            continue
        bars, sig = build_signals(daily, cfg, as_of, bench_daily)
        if len(bars) < cfg.slow + 2 or (as_of - bars.index[-1]).days > max_age_days:
            continue  # not enough history, or stale (suspended/delisted)
        last = sig.iloc[-1]
        failed = tuple(c[2:] for c in sig.columns if c.startswith("f_") and not last[c])
        d = bars.index[-1]
        latest = d if latest is None else max(latest, d)
        base = dict(ticker=t, strategy=cfg.name, bar_date=d, close=float(bars["Close"].iloc[-1]),
                    fast_ma=float(last["fast_ma"]), slow_ma=float(last["slow_ma"]))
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


def format_report(cfg: StrategyConfig, alerts: list[Alert], bar_date: pd.Timestamp | None,
                  n_scanned: int) -> tuple[str, str]:
    when = bar_date.strftime("%a %d %b %Y") if bar_date is not None else "n/a"
    title = f"{cfg.name}: {sum(not a.filtered_out for a in alerts)} signal(s) - {cfg.timeframe} bar {when}"
    if not alerts:
        body = f"No crosses on the {cfg.timeframe} bar ending {when} ({n_scanned} tickers scanned)."
    else:
        body = "\n".join(a.line() for a in alerts)
        body += f"\n\n{cfg.description}\n{n_scanned} tickers scanned."
    return title, body
