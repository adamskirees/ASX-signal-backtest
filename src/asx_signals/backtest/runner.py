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
from .portfolio import PortfolioResult, Sleeve, simulate_portfolio, summarise_portfolio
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
                 portfolio_only: bool = False, sizing: str | None = None) -> BacktestResult:
    """portfolio_only=True skips the event study and per-stock trades (faster, for walk-forward)."""
    as_of = as_of if as_of is not None else default_as_of()
    sizing = sizing or settings.sizing
    if cfg.kind == "combo":
        return _run_combo(store, tickers, cfg, settings, as_of, sizing)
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
            trades.append(simulate_trades(t, bars, sig, settings.costs, settings.trade_size, cfg.allow_short,
                                          exits=cfg.exits))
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
        from ..ranking import rank_panel
        pres = simulate_portfolio(panels, settings.costs, settings.trade_size, settings.max_positions,
                                  sizing=sizing, risk_bars=26 if cfg.timeframe == "weekly" else 60,
                                  momentum_bars=26 if cfg.timeframe == "weekly" else 126, exits=cfg.exits,
                                  rank_panel=rank_panel(panels["Close"], cfg.timeframe, settings.ranking))
        res.portfolio = pres
        res.portfolio_summary, res.portfolio_yearly = summarise_portfolio(
            pres, bench["Close"] if bench is not None else None, settings.train_test_split, cfg.timeframe)
    return res


def _to_daily(flags: pd.Series, daily_index: pd.DatetimeIndex) -> pd.Series:
    """Move weekly (Friday-labelled) flags onto the last trading day of each week."""
    out = pd.Series(False, index=daily_index)
    hits = flags.index[flags.fillna(False).astype(bool)]
    pos = daily_index.searchsorted(hits, side="right") - 1
    pos = pos[pos >= 0]
    out.iloc[pos] = True
    return out


def _run_combo(store: DataStore, tickers: list[str], cfg: StrategyConfig, settings: Settings,
               as_of: pd.Timestamp, sizing: str | None = None) -> BacktestResult:
    """Several strategies share one portfolio (e.g. trend-following + oversold reversal)."""
    members = [settings.strategies[n] for n in cfg.combine]
    bench_daily = store.load(settings.benchmark)
    opens, closes = {}, {}
    ent = [dict() for _ in members]
    ext = [dict() for _ in members]
    for t in tickers:
        daily = store.load(t)
        if daily is None or daily.empty:
            continue
        dbars = make_bars(daily, "daily", as_of)
        if len(dbars) < 60:
            continue
        opens[t], closes[t] = dbars["Open"], dbars["Close"]
        for k, m in enumerate(members):
            bars, sig = build_signals(daily, m, as_of, bench_daily)
            if m.timeframe == "weekly":
                ent[k][t] = _to_daily(sig["long_entry"], dbars.index)
                ext[k][t] = _to_daily(sig["long_exit"], dbars.index)
            else:
                ent[k][t], ext[k][t] = sig["long_entry"], sig["long_exit"]
    res = BacktestResult(cfg, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    if not closes:
        return res
    O, C = pd.DataFrame(opens).sort_index(), pd.DataFrame(closes).sort_index()
    sleeves = []
    for k, m in enumerate(members):
        rules = dict(m.exits)
        if m.timeframe == "weekly" and rules.get("max_hold_bars"):
            rules["max_hold_bars"] = rules["max_hold_bars"] * 5
        sleeves.append(Sleeve(m.name, pd.DataFrame(ent[k]), pd.DataFrame(ext[k]), rules, priority=k))
    warm = max(m.slow * (5 if m.timeframe == "weekly" else 1) for m in members)
    start = C.index[0]
    bench = make_bars(bench_daily, "daily", as_of) if bench_daily is not None else None
    if bench is not None:
        start = max(start, bench["Close"].first_valid_index())
    start = C.index[min(C.index.searchsorted(start) + warm, len(C) - 1)]
    O, C = O.loc[start:], C.loc[start:]
    sleeves = [Sleeve(sl.name, sl.long_entry.loc[start:], sl.long_exit.loc[start:], sl.exits, sl.priority)
               for sl in sleeves]
    from ..ranking import rank_panel
    pres = simulate_portfolio({"Open": O, "Close": C}, settings.costs, settings.trade_size, settings.max_positions,
                              sizing=sizing or settings.sizing, momentum_bars=126, sleeves=sleeves,
                              rank_panel=rank_panel(C, "daily", settings.ranking))
    res.portfolio = pres
    res.portfolio_summary, res.portfolio_yearly = summarise_portfolio(
        pres, bench["Close"] if bench is not None else None, settings.train_test_split, "daily")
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
