"""Command line entry point:  python -m asx_signals <command> ...

    strategies                       list configured strategies
    update-data                      download / refresh the local price cache
    backtest --strategy NAME|all     event study + trade backtest, reports written to reports/
    scan --strategy NAME [--notify discord ifttt] [--update]
"""
from __future__ import annotations

import argparse
import logging
import sys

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
        print(f"{s.name:<14} {s.timeframe:<7} {s.ma_type.upper()} {s.fast}/{s.slow}"
              f"{'  long+short' if s.allow_short else '  long only'}  - {s.description}")


def cmd_update(args, settings):
    store = DataStore(args.data_dir)
    tickers = load_watchlist(args.watchlist) + [settings.benchmark]
    status = store.update(tickers, full_start=args.start)
    missing = [t for t, s in status.items() if s == "no data"]
    print(f"updated {len(status) - len(missing)} tickers; {len(missing)} returned no data")
    if missing:
        print("no data (delisted or bad symbol?):", " ".join(missing))


def cmd_backtest(args, settings):
    from .backtest.runner import run_backtest, write_reports

    store = DataStore(args.data_dir)
    tickers = load_watchlist(args.watchlist)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format)
    for cfg in _strategies(settings, args.strategy):
        res = run_backtest(store, tickers, cfg, settings, as_of=_as_of(args.as_of))
        out = write_reports(res, args.reports_dir)
        print(f"\n=== {cfg.name}: {cfg.description} ===")
        if res.event_summary.empty:
            print("no signals (is the data cache populated? run update-data)")
            continue
        print("\nForward returns after each entry signal (horizon in bars):")
        print(res.event_summary.to_string(index=False))
        print("\nTrades (enter on cross, exit on opposite cross, after costs):")
        print(res.trade_summary.to_string(index=False))
        print(f"\nreports -> {out}")


def cmd_scan(args, settings):
    from .live.notify import notify
    from .live.scan import format_report, scan

    store = DataStore(args.data_dir)
    tickers = load_watchlist(args.watchlist)
    if args.update:
        store.update(tickers + [settings.benchmark], full_start=args.start)
    as_of = _as_of(args.as_of)
    for cfg in _strategies(settings, args.strategy):
        alerts, bar_date = scan(store, tickers, cfg, as_of)
        title, body = format_report(cfg, alerts, bar_date, len(tickers))
        print(f"{title}\n{body}\n")
        if args.notify and (alerts or args.notify_empty):
            sent = notify(title, body, cfg.name, args.notify)
            print(f"sent to: {', '.join(sent) or 'nothing (check env vars)'}")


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

    b = sub.add_parser("backtest")
    b.add_argument("--strategy", default="all")
    b.add_argument("--as-of", default=None, help="ignore data after this date (YYYY-MM-DD)")

    s = sub.add_parser("scan")
    s.add_argument("--strategy", default="all")
    s.add_argument("--as-of", default=None)
    s.add_argument("--update", action="store_true", help="refresh the data cache first")
    s.add_argument("--start", default="2000-01-01")
    s.add_argument("--notify", nargs="*", choices=["discord", "ifttt"], default=None)
    s.add_argument("--notify-empty", action="store_true", help="also send when there are no signals")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    settings = load_settings()
    {"strategies": cmd_strategies, "update-data": cmd_update,
     "backtest": cmd_backtest, "scan": cmd_scan}[args.cmd](args, settings)


if __name__ == "__main__":
    main()
