"""Command line entry point:  python -m asx_signals <command> ...

    strategies                       list configured strategies
    update-data                      download / refresh the local price cache
    backtest --strategy NAME|all     event study + trade backtest, reports written to reports/
    scan --strategy NAME[,NAME] [--notify discord ifttt] [--update] [--log live/signal_log.csv]
    track-record --log live/signal_log.csv
    sync-sheet --log live/signal_log.csv   (needs GOOGLE_SHEET_ID + GOOGLE_SERVICE_ACCOUNT_JSON)
    radar [--strategy reversal_daily_selloff] [--notify discord]   reversal setups not yet triggered
    fundamentals [--source drive|DIR] [--sheet]   import the broker exports, report coverage per stock
    real-trades [--sheet] [--notify discord]      your REAL LIFE TRADES tab vs the strategy exits
    lic-nta [--update] [--sheet] [--notify discord]   LIC discounts to NTA, alert when a gap gets wide
"""
from __future__ import annotations

import argparse
import re
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, REPORTS_DIR, load_settings, load_watchlist
from .data.bars import default_as_of
from .data.store import DataStore


def _strategies(settings, name: str):
    if name == "all":
        return list(settings.strategies.values())
    if name not in settings.strategies:
        sys.exit(f"unknown strategy {name!r}; choose from: {', '.join(settings.strategies)} or 'all'")
    return [settings.strategies[name]]


def _as_of(value: str | None) -> pd.Timestamp:
    return pd.Timestamp(value) if value else default_as_of()


def cmd_strategies(args, settings):
    for s in settings.strategies.values():
        print(f"{s.name:<18} {s.timeframe:<7} {s.ma_type.upper()} {s.fast}/{s.slow}"
              f"{'  long+short' if s.allow_short else '  long only'}  - {s.description}")


def cmd_update(args, settings):
    store = DataStore(args.data_dir)
    tickers = load_watchlist(args.watchlist) + [settings.benchmark]
    status = store.update(tickers, full_start=args.start)
    missing = [t for t, s in status.items() if s == "no data"]
    print(f"updated {len(status) - len(missing)} tickers; {len(missing)} returned no data")
    if missing:
        print("no data (delisted or bad symbol?):", " ".join(missing))


def cmd_check_tickers(args, settings):
    """Confirm every watchlist ticker is currently trading on Yahoo (data in the last 10 days)."""
    import time

    from .data.yahoo import download_daily

    tickers = load_watchlist(args.watchlist)
    found: dict[str, pd.DataFrame] = {}
    todo = list(tickers)
    for attempt in range(3):
        for i in range(0, len(todo), 20):
            found.update(download_daily(todo[i:i + 20], period="1mo"))
        todo = [t for t in todo if t not in found]
        if not todo:
            break
        time.sleep(5)

    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=10)
    ok = [t for t in tickers if t in found and found[t].index.max() >= cutoff]
    stale = [t for t in tickers if t in found and found[t].index.max() < cutoff]
    print(f"{len(tickers)} tickers checked: {len(ok)} trading, {len(stale)} stale, {len(todo)} no data")
    for t in stale:
        print(f"STALE   {t}  last bar {found[t].index.max().date()} (suspended or delisted?)")
    for t in todo:
        print(f"NO DATA {t}")
    if args.strict and (stale or todo):
        sys.exit(1)


def cmd_backtest(args, settings):
    from .backtest.runner import run_backtest, write_reports

    from .data.store import CachedStore

    store = CachedStore(DataStore(args.data_dir))
    tickers = load_watchlist(args.watchlist)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format)
    comparison = []
    sizings = [x.strip() for x in args.sizing.split(",")] if args.sizing else [None]
    runs = [(cfg, sz) for cfg in _strategy_list(settings, args.strategy) for sz in sizings]
    for cfg, sz in runs:
        res = run_backtest(store, tickers, cfg, settings, as_of=_as_of(args.as_of), sizing=sz)
        label = cfg.name if sz in (None, settings.sizing) and len(sizings) == 1 else f"{cfg.name} [{sz or settings.sizing}]"
        rdir = Path(args.reports_dir) / f"sizing_{sz}" if sz and sz != settings.sizing else args.reports_dir
        out = write_reports(res, rdir)
        print(f"\n=== {label}: {cfg.description} ===")
        if res.event_summary.empty and res.portfolio is None:
            print("no signals (is the data cache populated? run update-data)")
            continue
        if not res.event_summary.empty:
            print("\nForward returns after each entry signal (horizon in bars):")
            print(res.event_summary.to_string(index=False))
        if not res.trade_summary.empty:
            print("\nTrades (each stock on its own: enter on signal, exit on signal/stop, after costs):")
            print(res.trade_summary.to_string(index=False))
        if res.portfolio_summary is not None and not res.portfolio_summary.empty:
            p = res.portfolio
            print(f"\nPortfolio: ${settings.trade_size * settings.max_positions:,.0f} start, "
                  f"{settings.max_positions} slots x ${settings.trade_size:,.0f} ({sz or settings.sizing} sizing), "
                  f"benchmark {settings.benchmark}")
            print(res.portfolio_summary.to_string(index=False))
            n_taken = len(p.trades)
            print(f"positions taken: {n_taken}   entry signals skipped: {len(p.skipped)}"
                  + (f" ({p.skipped['reason'].value_counts().to_dict()})" if len(p.skipped) else ""))
            print(f"final equity: ${p.equity['equity'].iloc[-1]:,.0f}")
            if len(p.trades) and "sleeve" in p.trades and p.trades["sleeve"].nunique() > 1:
                by = p.trades.groupby("sleeve").agg(positions=("ret", "size"), win_rate=("ret", lambda r: (r > 0).mean()),
                                                     mean_ret=("ret", "mean"), total_pnl=("pnl", "sum"))
                print("\nPositions by strategy inside the portfolio:")
                print(by.to_string())
            print("\nCalendar-year returns:")
            print(res.portfolio_yearly.to_string())
            row = _comparison_row(cfg, res, settings)
            row["strategy"] = label
            comparison.append(row)
        print(f"\nreports -> {out}")
    if len(comparison) > 1:
        test = next(c for c in comparison[0] if c.startswith("test"))  # period label
        table = pd.DataFrame([{k: v for k, v in row.items() if k != test} for row in comparison])
        print(f"\n=== COMPARISON - test period ({comparison[0][test]}), portfolio of "
              f"{settings.max_positions} slots vs {settings.benchmark} ===")
        print(table.to_string(index=False))


def _comparison_row(cfg, res, settings) -> dict:
    ps = res.portfolio_summary
    test_label = next(p for p in ps["period"].unique() if p.startswith("test"))
    st = ps[(ps["period"] == test_label) & (ps["series"] == "strategy")].iloc[0]
    bm = ps[(ps["period"] == test_label) & (ps["series"] == "benchmark")]
    es = res.event_summary
    first_h = cfg.horizons[1] if len(cfg.horizons) > 1 else cfg.horizons[0]
    ev = es[(es["period"] == test_label) & (es["horizon"] == first_h) & (es["side"] == "long")] if not es.empty else es
    return {
        "test": test_label.split("(")[1].rstrip(")"),
        "strategy": cfg.name,
        "signals": int(ev["signals"].iloc[0]) if len(ev) else len(res.portfolio.trades),
        "fwd_horizon": f"{first_h} {'wk' if cfg.timeframe == 'weekly' else 'd'}" if len(ev) else "-",
        "fwd_excess": ev["mean_excess"].iloc[0] if len(ev) else float("nan"),
        "cagr": st["cagr"], "index_cagr": bm["cagr"].iloc[0] if len(bm) else float("nan"),
        "max_dd": st["max_drawdown"], "sharpe": st["sharpe"],
        "index_sharpe": bm["sharpe"].iloc[0] if len(bm) else float("nan"),
        "invested": st["avg_invested_pct"],
    }


def cmd_walk_forward(args, settings):
    import time

    from .backtest.runner import run_backtest
    from .backtest.walkforward import expand_candidates, to_weekly_returns, walk_forward
    from .data.store import CachedStore

    wf = settings.walk_forward
    if not wf:
        sys.exit("no walk_forward section in config/strategies.yaml")
    fams = wf["families"]
    names = list(fams) if args.family == "all_families" else [args.family]
    store = CachedStore(DataStore(args.data_dir))
    tickers = load_watchlist(args.watchlist)
    as_of = _as_of(args.as_of)
    bench_daily = store.load(settings.benchmark)
    bench = None
    if bench_daily is not None:
        from .data.bars import make_bars
        bench = make_bars(bench_daily, "daily", as_of)["Close"]

    def members(fam_name):
        fam = fams[fam_name]
        if "include" in fam:
            return [c for sub in fam["include"] for c in members(sub)]
        return expand_candidates(settings.strategies, fam)

    cache: dict[str, pd.Series] = {}
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60,
                  "display.float_format", "{:.3f}".format)
    out_root = Path(args.reports_dir) / "walk_forward"
    for fam_name in names:
        cands = members(fam_name)
        print(f"\n##### walk-forward family '{fam_name}': {len(cands)} candidates")
        for c in cands:
            if c.name not in cache:
                t0 = time.time()
                res = run_backtest(store, tickers, c, settings, as_of=as_of, portfolio_only=True)
                if res.portfolio is None:
                    continue
                cache[c.name] = to_weekly_returns(res.portfolio.equity["equity"])
                print(f"  simulated {c.name:<60} {time.time() - t0:5.0f}s")
        rets = {c.name: cache[c.name] for c in cands if c.name in cache}
        result = walk_forward(rets, bench, start_year=int(wf.get("start_year", 2013)),
                              lookback_years=int(wf.get("lookback_years", 5)), score=wf.get("score", "sharpe"),
                              switch_cost=float(wf.get("switch_cost", 0.004)),
                              min_history_years=float(wf.get("min_history_years", 3)),
                              include_index=bool(wf.get("include_index", True)))
        d = out_root / fam_name
        d.mkdir(parents=True, exist_ok=True)
        result.selections.to_csv(d / "selections.csv", index=False)
        result.returns.to_csv(d / "walk_forward_weekly_returns.csv")
        result.summary.to_csv(d / "comparison.csv", index=False)
        print(f"\nYear-by-year picks (chosen using only data before each year; score={wf.get('score', 'sharpe')}, "
              f"lookback={wf.get('lookback_years', 5)}y):")
        print(result.selections.to_string(index=False))
        print(f"\nOut-of-sample {result.selections['year'].min()}-{result.selections['year'].max()}: "
              f"walk-forward vs every fixed choice over the same period (ranked by Sharpe):")
        print(result.summary.to_string(index=False))


def cmd_candle_study(args, settings):
    """Pool every occurrence of every candlestick pattern across the watchlist; forward returns vs index."""
    from .backtest.events import forward_returns, summarise_events
    from .data.bars import make_bars
    from .signals.candles import BEARISH, BULLISH, NEUTRAL, detect_all

    store = DataStore(args.data_dir)
    as_of = _as_of(args.as_of)
    horizons = [int(h) for h in args.horizons.split(",")]
    bench_daily = store.load(settings.benchmark)
    bench = make_bars(bench_daily, args.timeframe, as_of) if bench_daily is not None else None
    per_pattern: dict[str, list[pd.DataFrame]] = {}
    for t in load_watchlist(args.watchlist):
        daily = store.load(t)
        if daily is None or daily.empty:
            continue
        bars = make_bars(daily, args.timeframe, as_of)
        if len(bars) < 60:
            continue
        turnover = (bars["Close"] * bars["Volume"]).rolling(20).median() / (5 if args.timeframe == "weekly" else 1)
        liquid = turnover >= args.min_turnover
        pats = detect_all(bars, context=not args.no_context)
        for name in pats:
            direction = -1 if name in BEARISH else 1
            ev = forward_returns(t, bars, pats[name] & liquid, horizons, bench, direction=direction)
            if not ev.empty:
                per_pattern.setdefault(name, []).append(ev)
    rows = []
    for name, evs in per_pattern.items():
        ev = pd.concat(evs, ignore_index=True)
        summ = summarise_events(ev, horizons, settings.train_test_split)
        for _, r in summ.iterrows():
            rows.append({"pattern": name, "type": "bullish" if name in BULLISH else "bearish" if name in BEARISH else "neutral",
                         **r.to_dict()})
    out = pd.DataFrame(rows)
    d = Path(args.reports_dir) / "candles"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"candle_study_{args.timeframe}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.3f}".format)
    print(f"Candlestick study ({args.timeframe} bars, {'with' if not args.no_context else 'without'} trend context, "
          f"liquid stocks only). Bearish patterns are scored as if shorting: positive = price fell.")
    print("Neutral patterns (doji, inside/outside bar) are scored long.")
    for h in horizons:
        tab = out[out["horizon"] == h].pivot_table(index=["type", "pattern"], columns="period",
                                                  values=["signals", "mean_excess", "beat_index_rate"])
        print(f"\n--- {h} bars after the pattern ---")
        print(tab.to_string())


def _strategy_list(settings, names: str):
    out = []
    for n in names.split(","):
        out += _strategies(settings, n.strip())
    return out


def cmd_scan(args, settings):
    from datetime import datetime, timezone

    from .live.notify import notify
    from .live.scan import format_report, rank_and_allocate, scan, tag_north_stars
    from .live.tracker import append, load_log, open_positions
    from .ranking import snapshot

    store = DataStore(args.data_dir)
    tickers = load_watchlist(args.watchlist)
    if args.update:
        store.update(tickers + [settings.benchmark], full_start=args.start)
    as_of = _as_of(args.as_of)
    log = load_log(args.log) if args.log else None
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    from .fundamentals.live import load as load_fund
    from .lic.nta import alert_text, load_discounts
    fund = load_fund(args.fund_scores)
    lic = alert_text(load_discounts(args.lic_discounts))
    # pass 1: scan and rank every strategy, so a trend + weekly BUY on the same day can tag each other
    runs = []
    for cfg in _strategy_list(settings, args.strategy):
        held = open_positions(log, cfg.name) if log is not None else None
        closes: dict = {}
        alerts, bar_date = scan(store, tickers, cfg, as_of, benchmark=settings.benchmark, held=held, closes=closes,
                                trade_size=settings.trade_size, fund=fund, lic=lic)
        scores = snapshot(closes, cfg.timeframe, settings.ranking, as_of)
        alerts = rank_and_allocate(alerts, scores, len(held) if held is not None else None, settings.max_positions)
        runs.append((cfg, held, alerts, bar_date))
    tag_north_stars({cfg.name: alerts for cfg, _, alerts, _ in runs}, log)
    # pass 2: report, notify and log
    for cfg, held, alerts, bar_date in runs:
        title, body = format_report(cfg, alerts, bar_date, len(tickers), len(held) if held is not None else None,
                                    settings.max_positions)
        print(f"{title}\n{body}\n")
        live = [a for a in alerts if not a.filtered_out]
        if args.notify and (live or args.notify_empty):
            sent = notify(title, body, cfg.name, args.notify)
            print(f"sent to: {', '.join(sent) or 'nothing (check env vars)'}")
        if args.log:
            star = lambda a: ", north star" if a.north_star else ""  # noqa: E731
            rows = [{"logged_at": now, "bar_date": a.bar_date, "strategy": cfg.name, "ticker": a.ticker,
                     "action": "BUY_FILTERED" if a.filtered_out else "BUY_SKIPPED" if a.skipped else a.action,
                     "price": round(a.close, 4),
                     "reason": (", ".join(a.failed) if a.filtered_out
                                else f"no free slot (rank {a.rank}, score {a.score:.2f}){star(a)}" if a.skipped
                                else f"rank {a.rank}, score {a.score:.2f}{star(a)}" if a.rank else a.reason)}
                    for a in alerts]
            added = append(args.log, rows)
            print(f"logged {added} new row(s) to {args.log}\n")


def _track(log, args, settings):
    """Live paper positions from the log, marked to each ticker's latest cached close."""
    from .data.bars import make_bars
    from .live.tracker import track_record

    store = DataStore(args.data_dir)
    as_of = _as_of(None)
    last_close = {}
    for t in log["ticker"].unique():
        d = store.load(t)
        if d is not None and not d.empty:
            last_close[t] = float(make_bars(d, "daily", as_of)["Close"].iloc[-1])
    bd = store.load(settings.benchmark)
    bench = make_bars(bd, "daily", as_of)["Close"] if bd is not None else None
    return track_record(log, last_close, bench)


def cmd_track_record(args, settings):
    """How have the live (logged) signals done so far? Marks open positions to the latest close."""
    from .live.tracker import load_log

    log = load_log(args.log)
    if log.empty:
        print(f"No signals logged yet in {args.log}.")
        return
    tr = _track(log, args, settings)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format)
    print(f"Live track record from {log['bar_date'].min().date()} ({len(log)} log rows). "
          "Prices are signal-bar closes (reference, not actual fills); index = " + settings.benchmark)
    if tr.empty:
        print("No positions yet.")
        return
    summ = tr.groupby(["strategy", "status"]).agg(positions=("return", "size"), win_rate=("return", lambda r: (r > 0).mean()),
                                                  avg_return=("return", "mean"), avg_vs_index=("vs_index", "mean"))
    print("\nSummary:")
    print(summ.to_string())
    print("\nPositions:")
    print(tr.sort_values(["strategy", "entry_date"]).to_string(index=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        tr.to_csv(args.out, index=False)


def _exit_levels(tr, args, settings) -> dict:
    """{(strategy, ticker): (price, rule, trend gap)}: the close that would trigger each open position's exit."""
    from .data.bars import make_bars
    from .live.levels import exit_plan

    out: dict = {}
    if tr is None or tr.empty:
        return out
    store = DataStore(args.data_dir)
    as_of = _as_of(None)
    for _, r in tr[tr["status"] == "open"].iterrows():
        cfg = settings.strategies.get(r["strategy"])
        daily = store.load(r["ticker"])
        if cfg is None or cfg.kind == "combo" or daily is None or daily.empty:
            continue
        p = exit_plan(cfg, make_bars(daily, cfg.timeframe, as_of), float(r["entry_price"]), pd.Timestamp(r["entry_date"]))
        out[(r["strategy"], r["ticker"])] = (p.price, p.rule, p.gap)
    return out


def _radar(strategy: str, log, args, settings):
    """(title, body, rows) for the reversal radar of `strategy`, skipping stocks it already holds."""
    from .live.radar import format_radar, market_state, radar
    from .live.tracker import open_positions

    if strategy not in settings.strategies:
        sys.exit(f"unknown strategy {strategy!r}")
    cfg = settings.strategies[strategy]
    store = DataStore(args.data_dir)
    as_of = _as_of(getattr(args, "as_of", None))
    market = market_state(cfg, store.load(settings.benchmark), as_of)
    held = set(open_positions(log, cfg.name)) if log is not None and not log.empty else set()
    rows = radar(store, load_watchlist(args.watchlist), cfg, as_of, held=held, market_ok=market.ok)
    bar_date = None
    bench = store.load(settings.benchmark)
    if bench is not None and not bench.empty:
        bar_date = bench.index[bench.index <= as_of].max()
    from . import dividends as divs
    from .fundamentals.live import load as load_fund
    fund = load_fund(getattr(args, "fund_scores", None))
    extras = {}
    for r in rows:
        d = store.load(r.ticker)
        y = divs.info(d, as_of).trailing_yield if d is not None and not d.empty else None
        extras[r.ticker] = (fund[r.ticker].total if r.ticker in fund else None, y)
    title, body = format_radar(cfg, rows, market, bar_date, top=args.top if hasattr(args, "top") else 15,
                               extras=extras)
    return title, body, rows


def cmd_radar(args, settings):
    """Stocks set up for the reversal BUY but not yet triggered; optionally send to Discord/IFTTT."""
    from .live.notify import notify
    from .live.tracker import load_log

    log = load_log(args.log) if args.log else None
    title, body, rows = _radar(args.strategy, log, args, settings)
    print(f"{title}\n{body}\n")
    if args.notify:
        sent = notify(title, body, f"radar:{args.strategy}", args.notify)
        print(f"sent to: {', '.join(sent) or 'nothing (check env vars)'}")


def cmd_seed(args, settings):
    """Copy the backtest portfolio's open positions into the live paper portfolio (labelled "seeded")."""
    from datetime import datetime, timezone

    from .live.tracker import append, load_log, seed_rows

    log = load_log(args.log)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    all_rows = []
    for name in [x.strip() for x in args.strategy.split(",")]:
        d = Path(args.reports) / name
        pt = pd.read_csv(d / "portfolio_trades.csv") if (d / "portfolio_trades.csv").exists() else None
        tr = pd.read_csv(d / "trades.csv") if (d / "trades.csv").exists() else None
        rows, notes = seed_rows(log, name, pt, tr, settings.max_positions, now)
        for n in notes:
            print(n)
        for r in rows:
            print(f"{name}: seed {r['ticker']:<8} signal {pd.Timestamp(r['bar_date']).date()}  price {r['price']:.3f}")
        all_rows += rows
    if args.dry_run:
        print(f"dry run - {len(all_rows)} position(s) would be seeded")
        return
    print(f"seeded {append(args.log, all_rows)} position(s) into {args.log}")


def _dividend_info(tickers, args) -> dict:
    """{ticker: DividendInfo} as of the latest bar, with franking from config/franking.csv."""
    from . import dividends as divs

    store = DataStore(args.data_dir)
    fr = divs.load_franking()
    as_of = _as_of(None)
    out = {}
    for t in dict.fromkeys(tickers):
        d = store.load(t)
        if d is not None and not d.empty:
            out[t] = divs.info(d, as_of, fr.get(t))
    return out


def cmd_sync_sheet(args, settings):
    """Rebuild the Google Sheet (Summary / Open positions / Closed trades / Signals) from the log."""
    import os
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from .live.sheets import build_tabs, explain_error, write_tabs
    from .live.tracker import load_log

    log = load_log(args.log)
    tr = _track(log, args, settings) if not log.empty else pd.DataFrame()
    updated = datetime.now(ZoneInfo("Australia/Brisbane")).strftime("%a %d %b %Y %I:%M %p (Brisbane)")
    open_tickers = list(tr.loc[tr["status"] == "open", "ticker"]) if not tr.empty else []
    from .fundamentals.live import load as load_fund
    fund = load_fund(args.fund_scores)
    tabs = build_tabs(log, tr, updated, settings.benchmark, _exit_levels(tr, args, settings),
                      _dividend_info(open_tickers, args), fund)
    if args.radar_strategy:
        from .live.sheets import radar_tab
        title, body, rows = _radar(args.radar_strategy, log, args, settings)
        preamble = [title, f"Updated {updated}"] + [ln for ln in body.splitlines()[:2]]
        tabs.insert(2, radar_tab(rows, preamble, _dividend_info([r.ticker for r in rows], args), fund))
    if args.dry_run:
        out = Path(args.dry_run)
        out.mkdir(parents=True, exist_ok=True)
        for t in tabs:
            pd.DataFrame(t.rows).to_csv(out / f"{t.name.lower().replace(' ', '_')}.csv", index=False, header=False)
            print(f"{t.name}: {len(t.rows) - t.header_row - 1} row(s)")
        print(f"dry run - tabs written as CSV to {out}")
        return
    sheet_id = args.sheet_id or os.environ.get("GOOGLE_SHEET_ID", "")
    creds = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "")
    if not sheet_id or not creds:
        print("Google Sheet not configured (GOOGLE_SHEET_ID / GOOGLE_SERVICE_ACCOUNT_JSON not set) - skipped.")
        return
    try:
        url = write_tabs(tabs, sheet_id, creds)
    except Exception as exc:  # noqa: BLE001 - report every failure the same way
        sys.exit("Google Sheet update failed: " + explain_error(exc, creds))
    print("Google Sheet updated: " + ", ".join(f"{t.name} ({len(t.rows) - t.header_row - 1})" for t in tabs))
    if url:
        print(url)


def _held_labels(log_path) -> dict[str, str]:
    """ticker -> 'held trend, held reversal' for open paper positions in the signal log."""
    from .live.tracker import load_log, open_positions
    log = load_log(log_path)
    if log.empty:
        return {}
    short = {"daily_fast_wk_state": "trend", "reversal_daily_selloff": "reversal", "weekly_long": "weekly",
             "weekly_long_state": "weekly"}
    out: dict[str, list[str]] = {}
    for strat in log["strategy"].dropna().unique():
        for t in open_positions(log, strat):
            out.setdefault(t, []).append("held " + short.get(strat, strat))
    return {t: ", ".join(v) for t, v in out.items()}


def cmd_fundamentals(args, settings):
    """Import the broker exports (Drive folder or a local folder) and report what we have per stock.
    Prints and publishes metadata only (periods, flags) - never the figures."""
    import os
    import tempfile
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from .fundamentals.coverage import coverage, coverage_tabs, report_text
    from .fundamentals.parse import parse_folder

    watch = load_watchlist(args.watchlist)
    creds = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "")
    skipped: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        if args.source == "drive":
            from .fundamentals import drive
            folder = args.folder or os.environ.get("GOOGLE_DRIVE_FOLDER_ID", "")
            if not folder or not creds:
                sys.exit("Drive not configured: set GOOGLE_DRIVE_FOLDER_ID and GOOGLE_SERVICE_ACCOUNT_JSON")
            try:
                paths, modified, skipped = drive.download(creds, folder, Path(tmp))
            except Exception as exc:  # noqa: BLE001
                sys.exit("Drive download failed: " + drive.explain_error(exc, creds))
            if not paths and not skipped:
                sys.exit("The Drive folder looks empty - check GOOGLE_DRIVE_FOLDER_ID and that the folder is "
                         "shared with the service account's email.")
        else:
            root = Path(args.source)
            paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".xls", ".xlsx", ".xml"))
            modified = {str(p): datetime.fromtimestamp(p.stat().st_mtime).isoformat() for p in paths}
        parsed = parse_folder(paths, set(watch), modified)
    cov = coverage(parsed, watch)
    if args.detail:
        from .fundamentals.coverage import detail_text
        dt = detail_text(parsed.financials, [x for x in re.split(r"[,\s]+", args.detail) if x])
        Path(args.detail_out or "fundamental_detail.txt").write_text(dt + "\n")
        print(f"detail for {args.detail} written to {args.detail_out or 'fundamental_detail.txt'}")
    text = report_text(cov, parsed.files, skipped)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    updated = datetime.now(ZoneInfo("Australia/Brisbane")).strftime("%a %d %b %Y %I:%M %p (Brisbane)")
    tabs = coverage_tabs(cov, parsed.files, skipped, updated)

    # scores: today's (with the latest close from the price cache) and month-end history for backtests
    from .fundamentals import score as fs
    w = fs.wide(parsed.financials, parsed.announcements)
    if not w.empty:
        store = DataStore(args.data_dir)
        closes = {}
        for t in w["ticker"].unique():
            d = store.load(t)
            if d is not None and not d.empty:
                closes[t] = d["Close"]
        closes = pd.DataFrame(closes)
        as_of = closes.index.max() if not closes.empty else pd.Timestamp.today().normalize()
        prices = closes.ffill().iloc[-1].dropna().to_dict() if not closes.empty else {}
        cur = fs.current_scores(w, prices, as_of)
        held = _held_labels(args.log) if args.log else {}
        if args.radar and Path(args.radar).exists():
            for line in Path(args.radar).read_text().splitlines():
                m = re.match(r"^([A-Z0-9]{2,5}\.AX)\s+\d", line)
                if m:
                    held[m.group(1)] = ", ".join(x for x in (held.get(m.group(1)), "radar") if x)
        tabs.insert(0, fs.score_tab(cur, updated, held))
        print(f"\nScored {len(cur)} stock(s) as of {as_of:%d %b %Y} ({len(prices)} with a current price).")
        if args.scores_out:
            cur.to_csv(args.scores_out, index=False, float_format="%.4g")
        if args.history_out:
            h = fs.history(w, closes if not closes.empty else pd.DataFrame(index=[as_of]))
            h.to_csv(args.history_out, index=False, float_format="%.4g")
            print(f"History: {len(h)} month-end scores, {h['date'].min():%m/%Y}-{h['date'].max():%m/%Y}" if len(h) else "History: none")
    if args.dry_run:
        out = Path(args.dry_run)
        out.mkdir(parents=True, exist_ok=True)
        for t in tabs:
            pd.DataFrame(t.rows).to_csv(out / f"{t.name.lower().replace(' ', '_')}.csv", index=False, header=False)
        print(f"dry run - tabs written as CSV to {out}")
        return
    sheet_id = args.sheet_id or os.environ.get("GOOGLE_SHEET_ID", "")
    if not args.sheet or not sheet_id or not creds:
        return
    from .live.sheets import explain_error, write_tabs
    try:
        write_tabs(tabs, sheet_id, creds)
    except Exception as exc:  # noqa: BLE001
        sys.exit("Google Sheet update failed: " + explain_error(exc, creds))
    print("Google Sheet updated: " + ", ".join(t.name for t in tabs))


def cmd_real_trades(args, settings):
    """Check your REAL LIFE TRADES tab against each strategy's exit rule; alert on SELLs."""
    import csv
    import os
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from .fundamentals.live import load as load_fund
    from .live import real_trades as rt
    from .live.notify import notify
    from .live.tracker import load_log

    creds = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "")
    sheet_id = args.sheet_id or os.environ.get("GOOGLE_SHEET_ID", "")
    if args.from_csv:
        with open(args.from_csv, newline="") as fh:
            values = list(csv.reader(fh))
    else:
        if not sheet_id or not creds:
            print("Google Sheet not configured - skipped.")
            return
        from .live.sheets import explain_error
        try:
            values = rt.read_tab(sheet_id, creds)
        except Exception as exc:  # noqa: BLE001
            sys.exit("Reading your trades failed: " + explain_error(exc, creds))
        if values is None:
            print(f"No '{rt.TAB}' tab in the sheet - nothing to check.")
            return
    store = DataStore(args.data_dir)
    known = set(load_watchlist(args.watchlist)) | set(store.tickers())
    trades = rt.parse_rows(values, known)
    as_of = _as_of(args.as_of)
    bench = store.load(settings.benchmark)
    if bench is not None and not bench.empty:
        as_of = min(as_of, bench.index.max())
    log = load_log(args.log) if args.log else None
    df = rt.evaluate(trades, store, settings, as_of, log, load_fund(args.fund_scores))
    title, body = rt.format_message(df, as_of)
    print(f"{title}\n{body}\n")
    if args.out:
        Path(args.out).write_text(f"{title}\n{body}\n")
    n_sell = int((df["sell_today"] != "").sum()) if not df.empty else 0
    if args.notify and (n_sell or args.notify_empty):
        sent = notify(title, body, "real-trades", args.notify)
        print(f"sent to: {', '.join(sent) or 'nothing (check env vars)'}")
    if args.from_csv or not args.sheet:
        return
    from .live.sheets import write_tabs
    updated = datetime.now(ZoneInfo("Australia/Brisbane")).strftime("%a %d %b %Y %I:%M %p (Brisbane)")
    try:
        write_tabs([rt.tracking_tab(df, updated)], sheet_id, creds)
        print(f"Google Sheet updated: {rt.OUT_TAB}")
    except Exception as exc:  # noqa: BLE001
        sys.exit("Google Sheet update failed: " + str(exc))


def cmd_best_week(args, settings):
    """Friday 'best of the week': the week's trend and weekly BUYs (taken or skipped), North Star first."""
    from .fundamentals.live import load as load_fund
    from .live import best
    from .live.notify import notify
    from .live.tracker import load_log

    log = load_log(args.log)
    store = DataStore(args.data_dir)
    as_of = _as_of(args.as_of)
    bench = store.load(settings.benchmark)
    if bench is not None and not bench.empty:
        as_of = min(as_of, bench.index.max())
    ps = best.picks(log, as_of, load_fund(args.fund_scores), store, days=args.days)
    title, body = best.format_message(ps, as_of, args.top)
    print(f"{title}\n{body}\n")
    if args.out:
        Path(args.out).write_text(f"{title}\n{body}\n")
    if args.notify and ps:
        sent = notify(title, body, "best-week", args.notify)
        print(f"sent to: {', '.join(sent) or 'nothing (check env vars)'}")


def cmd_holdings(args, settings):
    """Holdings watch: check every stock you own (MY HOLDINGS + open REAL LIFE TRADES) for shock drops."""
    import csv
    import os
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from .live import holdings as hw
    from .live import real_trades as rt
    from .live.notify import notify

    def read_csv(path):
        with open(path, newline="") as fh:
            return list(csv.reader(fh))

    creds = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "")
    sheet_id = args.sheet_id or os.environ.get("GOOGLE_SHEET_ID", "")
    if args.from_csv or args.trades_csv:
        hold_vals = read_csv(args.from_csv) if args.from_csv else None
        trade_vals = read_csv(args.trades_csv) if args.trades_csv else None
    else:
        if not sheet_id or not creds:
            print("Google Sheet not configured - skipped.")
            return
        import json as _json

        import gspread

        from .live.sheets import explain_error
        try:
            client = gspread.service_account_from_dict(_json.loads(creds))
            hold_vals = rt.read_tab(sheet_id, creds, client=client, name=hw.TAB)
            trade_vals = rt.read_tab(sheet_id, creds, client=client, name=rt.TAB)
        except Exception as exc:  # noqa: BLE001
            sys.exit("Reading your holdings failed: " + explain_error(exc, creds))
        if hold_vals is None:
            print(f"No '{hw.TAB}' tab yet - watching open REAL LIFE TRADES rows only.")
    store = DataStore(args.data_dir)
    holdings = hw.parse_holdings(hold_vals)
    trades = rt.parse_rows(trade_vals or [], set())
    watch = hw.combine(holdings, trades)
    if not args.no_fetch:   # stocks that aren't on the watchlist (e.g. PXA) are downloaded here
        wl = set(load_watchlist(args.watchlist))
        extra = sorted(h.ticker for h in watch if not h.problems and h.ticker not in wl)
        if extra:
            st = store.update(extra)
            print("fetched: " + ", ".join(f"{t} {s}" for t, s in st.items()))
    as_of = _as_of(args.as_of)
    bench = store.load(settings.benchmark)
    if bench is not None and not bench.empty:
        as_of = min(as_of, bench.index.max())
    df = hw.evaluate(watch, store, as_of)
    title, body = hw.format_message(df, as_of)
    print(f"{title}\n{body}\n")
    if args.out:
        Path(args.out).write_text(f"{title}\n{body}\n")
    n_alert = int((df["alert"] != "").sum()) if not df.empty else 0
    if args.notify and (n_alert or args.notify_empty):
        sent = notify(title, body, "holdings", args.notify)
        print(f"sent to: {', '.join(sent) or 'nothing (check env vars)'}")
    if args.from_csv or args.trades_csv or not args.sheet:
        return
    from .live.sheets import write_tabs
    updated = datetime.now(ZoneInfo("Australia/Brisbane")).strftime("%a %d %b %Y %I:%M %p (Brisbane)")
    try:
        write_tabs([hw.watch_tab(df, updated)], sheet_id, creds)
        print(f"Google Sheet updated: {hw.OUT_TAB}")
    except Exception as exc:  # noqa: BLE001
        sys.exit("Google Sheet update failed: " + str(exc))


def cmd_lic_nta(args, settings):
    """LIC discounts to NTA: read new NTA reports from the ASX, alert when a gap gets wide."""
    import os
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from .data.bars import make_bars
    from .lic import nta
    from .live.notify import notify

    codes = nta.load_codes(args.codes)
    store = DataStore(args.data_dir)
    if args.update:
        store.update([f"{c}.AX" for c in codes], full_start="2010-01-01")
    hist = nta.load_history(args.history)
    if not args.no_fetch:
        new = nta.fetch_new(codes, hist)
        if len(new):
            hist = pd.concat([hist, new], ignore_index=True)
            Path(args.history).parent.mkdir(parents=True, exist_ok=True)
            hist.sort_values(["code", "as_at", "released"]).to_csv(args.history, index=False)
        print(f"{len(new)} new NTA report(s); {len(hist)} in the history")
    as_of = _as_of(args.as_of)
    closes = {}
    for c in codes:
        d = store.load(f"{c}.AX")
        if d is not None and not d.empty:
            closes[c] = make_bars(d, "daily", as_of)["Close"]
    bench = store.load(settings.benchmark)
    index_close = make_bars(bench, "daily", as_of)["Close"] if bench is not None and not bench.empty else None
    if index_close is not None and len(index_close):
        as_of = min(as_of, index_close.index[-1])
    st = nta.states(hist, closes, index_close, as_of)
    today = nta.discount_rows(st, as_of)
    prev = nta.load_discounts(args.discounts)
    newly = nta.newly_wide(today, prev)
    keep = prev[prev["date"] != pd.Timestamp(as_of).normalize()] if not prev.empty else prev
    out = pd.concat([keep, today], ignore_index=True) if not keep.empty else today
    Path(args.discounts).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.discounts, index=False)
    title, body = nta.format_message(st, newly, as_of)
    print(f"{title}\n{body}\n")
    if args.out:
        Path(args.out).write_text(f"{title}\n{body}\n")
    if args.notify and (newly or args.notify_empty):
        sent = notify(title, body, "lic-nta", args.notify)
        print(f"sent to: {', '.join(sent) or 'nothing (check env vars)'}")
    if args.sheet:
        sheet_id, creds = os.environ.get("GOOGLE_SHEET_ID", ""), os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "")
        if sheet_id and creds:
            from .live.sheets import explain_error, write_tabs
            updated = datetime.now(ZoneInfo("Australia/Brisbane")).strftime("%a %d %b %Y %I:%M %p (Brisbane)")
            try:
                write_tabs([nta.sheet_tab(st, updated)], sheet_id, creds)
                print(f"Google Sheet updated: {nta.TAB}")
            except Exception as exc:  # noqa: BLE001
                sys.exit("Google Sheet update failed: " + explain_error(exc, creds))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="asx_signals")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--reports-dir", default=str(REPORTS_DIR))
    p.add_argument("--watchlist", default=None, help="path to watchlist file (default config/watchlist.txt)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("strategies")

    u = sub.add_parser("update-data")
    u.add_argument("--start", default="2000-01-01", help="history start for new tickers")

    c = sub.add_parser("check-tickers", help="confirm every watchlist ticker is currently trading")
    c.add_argument("--strict", action="store_true", help="exit with an error if any ticker fails")

    b = sub.add_parser("backtest")
    b.add_argument("--strategy", default="all")
    b.add_argument("--as-of", default=None, help="ignore data after this date (YYYY-MM-DD)")
    b.add_argument("--sizing", default=None, help="override portfolio sizing, e.g. risk or equal_weight,risk")

    w = sub.add_parser("walk-forward", help="pick the best strategy each year using only past data")
    w.add_argument("--family", default="all_families", help="family from walk_forward.families, or all_families")
    w.add_argument("--as-of", default=None)

    cs = sub.add_parser("candle-study", help="what happened after each candlestick pattern (pooled, vs index)")
    cs.add_argument("--timeframe", default="daily", choices=["daily", "weekly"])
    cs.add_argument("--horizons", default="5,10,20")
    cs.add_argument("--min-turnover", type=float, default=500000)
    cs.add_argument("--no-context", action="store_true", help="ignore the prior-trend requirement")
    cs.add_argument("--as-of", default=None)

    s = sub.add_parser("scan")
    s.add_argument("--strategy", default="all")
    s.add_argument("--as-of", default=None)
    s.add_argument("--update", action="store_true", help="refresh the data cache first")
    s.add_argument("--start", default="2000-01-01")
    s.add_argument("--notify", nargs="*", choices=["discord", "ifttt"], default=None)
    s.add_argument("--notify-empty", action="store_true", help="also send when there are no signals")
    s.add_argument("--log", default=None, help="signal log CSV: record signals and only SELL what was bought")
    s.add_argument("--fund-scores", default="live/fundamental_scores.csv", help="fundamentals scores CSV (shown if present)")
    s.add_argument("--lic-discounts", default="live/lic_discounts.csv", help="LIC NTA discounts (shown for LICs)")

    t = sub.add_parser("track-record", help="how the logged live signals have performed")
    t.add_argument("--log", default="live/signal_log.csv")
    t.add_argument("--out", default=None, help="also write the positions table to this CSV")

    g = sub.add_parser("sync-sheet", help="rebuild the Google Sheet from the signal log")
    g.add_argument("--log", default="live/signal_log.csv")
    g.add_argument("--sheet-id", default=None, help="default: $GOOGLE_SHEET_ID (an id or the sheet URL)")
    g.add_argument("--dry-run", default=None, metavar="DIR", help="write the tabs as CSVs to DIR instead")

    g.add_argument("--radar-strategy", default=None, help="also rebuild the Radar tab for this reversal strategy")
    g.add_argument("--fund-scores", default="live/fundamental_scores.csv", help="fundamentals scores CSV (shown if present)")

    r = sub.add_parser("radar", help="stocks set up for a reversal BUY that haven't triggered yet")
    r.add_argument("--strategy", default="reversal_daily_selloff")
    r.add_argument("--log", default=None, help="signal log, to skip stocks already held")
    r.add_argument("--as-of", default=None)
    r.add_argument("--top", type=int, default=15, help="rows in the message (the sheet gets all)")
    r.add_argument("--notify", nargs="*", choices=["discord", "ifttt"], default=None)
    r.add_argument("--fund-scores", default="live/fundamental_scores.csv", help="fundamentals scores CSV (shown if present)")

    sd = sub.add_parser("seed", help="copy the backtest portfolio's open positions into the live log")
    sd.add_argument("--reports", default=str(REPORTS_DIR), help="backtest reports folder")
    sd.add_argument("--strategy", required=True, help="comma list of strategies to seed")
    sd.add_argument("--log", default="live/signal_log.csv")
    sd.add_argument("--dry-run", action="store_true")

    ln = sub.add_parser("lic-nta", help="LIC discounts to NTA from their ASX reports; alert when wide")
    ln.add_argument("--codes", default="config/lics.txt")
    ln.add_argument("--history", default="live/lic_nta.csv")
    ln.add_argument("--discounts", default="live/lic_discounts.csv")
    ln.add_argument("--as-of", default=None)
    ln.add_argument("--update", action="store_true", help="refresh the LICs' prices first")
    ln.add_argument("--no-fetch", action="store_true", help="don't read the ASX; use the saved history")
    ln.add_argument("--out", default=None)
    ln.add_argument("--sheet", action="store_true", help="also write the 'LIC discounts' tab")
    ln.add_argument("--notify", nargs="*", choices=["discord", "ifttt"], default=None)
    ln.add_argument("--notify-empty", action="store_true", help="send even when nothing newly widened")

    rtp = sub.add_parser("real-trades", help="check your REAL LIFE TRADES tab against the strategy exits")
    rtp.add_argument("--log", default=None, help="signal log, to show the paper signal each trade followed")
    rtp.add_argument("--as-of", default=None)
    rtp.add_argument("--sheet-id", default=None)
    rtp.add_argument("--sheet", action="store_true", help="also write the 'Real trades tracking' tab")
    rtp.add_argument("--from-csv", default=None, help="read the trades from a CSV export instead of the sheet")
    rtp.add_argument("--out", default=None, help="also write the message to this file")
    rtp.add_argument("--notify", nargs="*", choices=["discord", "ifttt"], default=None)
    rtp.add_argument("--notify-empty", action="store_true", help="send even when nothing needs selling")
    rtp.add_argument("--fund-scores", default="live/fundamental_scores.csv")

    hw = sub.add_parser("holdings", help="watch every stock you own for shock drops (MY HOLDINGS + open trades)")
    hw.add_argument("--as-of", default=None)
    hw.add_argument("--sheet-id", default=None)
    hw.add_argument("--sheet", action="store_true", help="also write the 'Holdings watch' tab")
    hw.add_argument("--from-csv", default=None, help="read MY HOLDINGS from a CSV export instead of the sheet")
    hw.add_argument("--trades-csv", default=None, help="read REAL LIFE TRADES from a CSV export")
    hw.add_argument("--no-fetch", action="store_true", help="don't download stocks that aren't on the watchlist")
    hw.add_argument("--out", default=None, help="also write the message to this file")
    hw.add_argument("--notify", nargs="*", choices=["discord", "ifttt"], default=None)
    hw.add_argument("--notify-empty", action="store_true", help="send even when there are no alerts")

    bw = sub.add_parser("best-week", help="Friday list: the week's best trend/weekly BUYs, taken or skipped")
    bw.add_argument("--log", default="live/signal_log.csv")
    bw.add_argument("--as-of", default=None)
    bw.add_argument("--days", type=int, default=7, help="look back this many calendar days (default 7)")
    bw.add_argument("--top", type=int, default=10, help="how many to list (default 10)")
    bw.add_argument("--fund-scores", default="live/fundamental_scores.csv")
    bw.add_argument("--out", default=None, help="also write the message to this file")
    bw.add_argument("--notify", nargs="*", choices=["discord", "ifttt"], default=None)

    fu = sub.add_parser("fundamentals", help="import the broker exports and report coverage per stock")
    fu.add_argument("--source", default="drive", help="'drive' (GOOGLE_DRIVE_FOLDER_ID) or a local folder")
    fu.add_argument("--folder", default=None, help="Drive folder id or URL (default $GOOGLE_DRIVE_FOLDER_ID)")
    fu.add_argument("--sheet", action="store_true", help="also write the Fundamentals tabs to the Google Sheet")
    fu.add_argument("--sheet-id", default=None)
    fu.add_argument("--out", default=None, help="also write the text report to this file")
    fu.add_argument("--dry-run", default=None, metavar="DIR", help="write the Sheet tabs as CSVs to DIR")
    fu.add_argument("--log", default=None, help="signal log, to mark held stocks on the scores tab")
    fu.add_argument("--detail", default=None, help="comma list of codes: write their key figures by period")
    fu.add_argument("--detail-out", default=None)
    fu.add_argument("--radar", default=None, help="latest radar text, to mark radar stocks on the scores tab")
    fu.add_argument("--scores-out", default=None, help="write today's scores (CSV)")
    fu.add_argument("--history-out", default=None, help="write month-end score history (CSV) for backtests")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    settings = load_settings()
    {"strategies": cmd_strategies, "update-data": cmd_update, "check-tickers": cmd_check_tickers, "walk-forward": cmd_walk_forward, "candle-study": cmd_candle_study, "track-record": cmd_track_record,
     "sync-sheet": cmd_sync_sheet, "radar": cmd_radar, "seed": cmd_seed, "fundamentals": cmd_fundamentals,
     "real-trades": cmd_real_trades, "lic-nta": cmd_lic_nta, "holdings": cmd_holdings, "best-week": cmd_best_week,
     "backtest": cmd_backtest, "scan": cmd_scan}[args.cmd](args, settings)


if __name__ == "__main__":
    main()
