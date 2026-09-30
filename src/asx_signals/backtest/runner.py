"""Run one strategy across the whole universe and write reports."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import Settings, StrategyConfig
from ..data.bars import default_as_of, make_bars
from ..data.store import DataStore
from ..signals.golden_cross import golden_cross
from .events import forward_returns, summarise_events
from .trades import simulate_trades, summarise_trades

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy: StrategyConfig
    events: pd.DataFrame
    event_summary: pd.DataFrame
    trades: pd.DataFrame
    trade_summary: pd.DataFrame


def run_backtest(store: DataStore, tickers: list[str], cfg: StrategyConfig, settings: Settings,
                 as_of: pd.Timestamp | None = None) -> BacktestResult:
    as_of = as_of if as_of is not None else default_as_of()
    bench_daily = store.load(settings.benchmark)
    bench = make_bars(bench_daily, cfg.timeframe, as_of) if bench_daily is not None else None
    if bench is None:
        log.warning("benchmark %s not in data store - excess returns skipped", settings.benchmark)

    events, trades = [], []
    for t in tickers:
        daily = store.load(t)
        if daily is None or daily.empty:
            continue
        bars = make_bars(daily, cfg.timeframe, as_of)
        if len(bars) < cfg.slow + 2:
            continue
        sig = golden_cross(bars, cfg)
        events.append(forward_returns(t, bars, sig["long_entry"], cfg.horizons, bench, direction=1))
        if cfg.allow_short:
            events.append(forward_returns(t, bars, sig["short_entry"], cfg.horizons, bench, direction=-1))
        trades.append(simulate_trades(t, bars, sig, settings.costs, settings.trade_size, cfg.allow_short))

    ev = pd.concat([e for e in events if not e.empty], ignore_index=True) if any(not e.empty for e in events) else pd.DataFrame()
    tr = pd.concat([x for x in trades if not x.empty], ignore_index=True) if any(not x.empty for x in trades) else pd.DataFrame()

    ev_sum = pd.concat([summarise_events(ev[ev["direction"] == d], cfg.horizons, settings.train_test_split).assign(side=s)
                        for d, s in ((1, "long"), (-1, "short")) if not ev.empty and (ev["direction"] == d).any()],
                       ignore_index=True) if not ev.empty else pd.DataFrame()
    return BacktestResult(cfg, ev, ev_sum, tr, summarise_trades(tr, settings.train_test_split))


def write_reports(res: BacktestResult, out_dir: Path) -> Path:
    d = Path(out_dir) / res.strategy.name
    d.mkdir(parents=True, exist_ok=True)
    res.events.to_csv(d / "events.csv", index=False)
    res.event_summary.to_csv(d / "event_summary.csv", index=False)
    res.trades.to_csv(d / "trades.csv", index=False)
    res.trade_summary.to_csv(d / "trade_summary.csv", index=False)
    return d
