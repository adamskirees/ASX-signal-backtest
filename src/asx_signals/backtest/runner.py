"""Run one strategy across the whole universe and write reports."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import Settings, StrategyConfig
from ..data.bars import default_as_of, make_bars
from ..data.store import DataStore
from ..signals.strategy import build_signals
from .events import forward_returns, summarise_events
from .portfolio import PortfolioResult, simulate_portfolio, summarise_portfolio
from .trades import simulate_trades, summarise_trades

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy: StrategyConfig
    events: pd.DataFrame
    event_summary: pd.DataFrame
    trades: pd.DataFrame
    trade_summary: pd.DataFrame
    portfolio: PortfolioResult | None = None
    portfolio_summary: pd.DataFrame | None = None
    portfolio_yearly: pd.DataFrame | None = None


def run_backtest(store: DataStore, tickers: list[str], cfg: StrategyConfig, settings: Settings,
                 as_of: pd.Timestamp | None = None, portfolio: bool = True,
                 portfolio_only: bool = False) -> BacktestResult:
    """portfolio_only=True skips the event study and per-stock trades (faster, for walk-forward)."""
    as_of = as_of if as_of is not None else default_as_of()
    bench_daily = store.load(settings.benchmark)
    bench = make_bars(bench_daily, cfg.timeframe, as_of) if bench_daily is not None else None
    if bench is None:
        log.warning("benchmark %s not in data store - excess returns skipped", settings.benchmark)

    events, trades = [], []
    panel_cols: dict[str, dict[str, pd.Series]] = {k: {} for k in ("Open", "Close", "long_entry", "long_exit")}
    for t in tickers:
        daily = store.load(t)
        if daily is None or daily.empty:
            continue
        bars, sig = build_signals(daily, cfg, as_of, bench_daily)
        if len(bars) < cfg.slow + 2:
            continue
        if not portfolio_only:
            events.append(forward_returns(t, bars, sig["long_entry"], cfg.horizons, bench, direction=1))
            if cfg.allow_short:
                events.append(forward_returns(t, bars, sig["short_entry"], cfg.horizons, bench, direction=-1))
            trades.append(simulate_trades(t, bars, sig, settings.costs, settings.trade_size, cfg.allow_short))
        for k in ("Open", "Close"):
            panel_cols[k][t] = bars[k]
        for k in ("long_entry", "long_exit"):
            panel_cols[k][t] = sig[k]

    ev = pd.concat([e for e in events if not e.empty], ignore_index=True) if any(not e.empty for e in events) else pd.DataFrame()
    tr = pd.concat([x for x in trades if not x.empty], ignore_index=True) if any(not x.empty for x in trades) else pd.DataFrame()
    ev_sum = pd.concat([summarise_events(ev[ev["direction"] == d], cfg.horizons, settings.train_test_split).assign(side=s)
                        for d, s in ((1, "long"), (-1, "short")) if not ev.empty and (ev["direction"] == d).any()],
                       ignore_index=True) if not ev.empty else pd.DataFrame()
    res = BacktestResult(cfg, ev, ev_sum, tr, summarise_trades(tr, settings.train_test_split))

    if portfolio and panel_cols["Close"]:
        panels = {k: pd.DataFrame(v).sort_index() for k, v in panel_cols.items()}
        # start once the benchmark exists and the slowest MA has had time to warm up
        start = panels["Close"].index[0]
        if bench is not None:
            start = max(start, bench["Close"].first_valid_index())
        start = panels["Close"].index[min(panels["Close"].index.searchsorted(start) + cfg.slow,
                                          len(panels["Close"]) - 1)]
        panels = {k: v.loc[start:] for k, v in panels.items()}
        pres = simulate_portfolio(panels, settings.costs, settings.trade_size, settings.max_positions,
                                  sizing=settings.sizing,
                                  momentum_bars=26 if cfg.timeframe == "weekly" else 126)
        res.portfolio = pres
        res.portfolio_summary, res.portfolio_yearly = summarise_portfolio(
            pres, bench["Close"] if bench is not None else None, settings.train_test_split, cfg.timeframe)
    return res


def write_reports(res: BacktestResult, out_dir: Path) -> Path:
    d = Path(out_dir) / res.strategy.name
    d.mkdir(parents=True, exist_ok=True)
    res.events.to_csv(d / "events.csv", index=False)
    res.event_summary.to_csv(d / "event_summary.csv", index=False)
    res.trades.to_csv(d / "trades.csv", index=False)
    res.trade_summary.to_csv(d / "trade_summary.csv", index=False)
    if res.portfolio is not None:
        res.portfolio.equity.to_csv(d / "portfolio_equity.csv")
        res.portfolio.trades.to_csv(d / "portfolio_trades.csv", index=False)
        res.portfolio.skipped.to_csv(d / "portfolio_skipped.csv", index=False)
        res.portfolio_summary.to_csv(d / "portfolio_summary.csv", index=False)
        res.portfolio_yearly.to_csv(d / "portfolio_yearly.csv")
    return d
