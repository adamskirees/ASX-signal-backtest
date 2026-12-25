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
from .levels import exit_plan, risk_levels, summary
from .. import dividends as divs
from ..fundamentals.live import LEGEND, short as fund_short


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
    shares: int | None = None       # BUYs: shares for one trade_size position at the signal close
    sell_below: float | None = None  # BUYs: a close at/below this on the next bar would be an exit
    sell_rule: str = ""             # which exit rule sets sell_below
    sell_days: int = 1              # 1 = next close; 5 = closes at/below it for a week (strong trends)
    div_info: str = ""              # BUYs: yield, franking, next ex-dividend (estimate)
    fund_info: str = ""             # BUYs: fundamentals score (fundamentals/live.py)
    risk_info: str = ""             # weekly BUYs: distance to the slow avg and a 2xATR level
    north_star: str = ""            # BUYs: the partner strategy also signalled BUY recently (tag_north_stars)

    def risk(self) -> str:
        return ("      risk: " + self.risk_info) if self.risk_info else ""

    def plan(self) -> str:
        """Second line of a BUY: what to buy and where it would be sold."""
        parts = []
        if self.shares:
            parts.append(f"~{self.shares:,} shares (${self.shares * self.close:,.0f})")
        if self.sell_below:
            pct = self.sell_below / self.close - 1
            when = "next close" if self.sell_days == 1 else f"{self.sell_days} closes"
            rule = self.sell_rule.split(" if it closes")[0]
            parts.append(f"sells if {when} < {self.sell_below:.3f} ({pct:+.1%}, {rule})")
        return ("      " + " | ".join(parts)) if parts else ""

    def line(self) -> str:
        if self.filtered_out:
            return f"{self.ticker} (blocked by {', '.join(self.failed) or 'filters'})"
        if self.action == "BUY":
            head = f"BUY  {self.ticker:<7} {self.close:>8.3f}"
            if self.score is not None:
                parts = [f"score {self.score:.2f}"]
                if self.momentum is not None and self.momentum == self.momentum:
                    parts.append(f"6m {self.momentum:+.0%}")
                if self.fundamentals is not None and self.fundamentals == self.fundamentals:
                    parts.append(f"fund {self.fundamentals:g}")
                tag = f"  {PAPER_FULL}" if self.skipped else ""
                star = f"  {STAR} NORTH STAR" if self.north_star else ""
                head = f"#{self.rank} BUY {self.ticker:<7} {self.close:>8.3f}  {', '.join(parts)}{star}{tag}"
            plan = "" if self.skipped else self.plan()
            out = head + ("\n" + plan if plan else "")
            if self.north_star:
                out += f"\n      {STAR} NORTH STAR: {self.north_star}"
            if not self.skipped and self.risk_info:
                out += "\n" + self.risk()
            for info in (self.fund_info, self.div_info):    # shown for skipped BUYs too: still worth knowing
                if info:
                    out += "\n      " + info
            return out
        extra = ""
        if self.action == "SELL" and self.entry_price:
            extra = f"  {self.close / self.entry_price - 1:+.1%} since signal"
            if self.reason != "signal":
                extra += f"  [{self.reason}]"
        return f"{self.action:<4} {self.ticker:<7} {self.close:>8.3f}{extra}"


def scan(store: DataStore, tickers: list[str], cfg: StrategyConfig, as_of: pd.Timestamp,
         max_age_days: int = 7, benchmark: str | None = None,
         held: dict[str, dict] | None = None,
         closes: dict[str, pd.Series] | None = None,
         trade_size: float | None = None,
         fund: dict | None = None, lic: dict | None = None) -> tuple[list[Alert], pd.Timestamp | None]:
    """Return alerts on each ticker's latest completed bar, plus the bar date scanned.
    If `closes` is a dict, every ticker's close series is collected into it (for ranking).
    With `trade_size`, BUYs carry a share count; every BUY carries its exit price (levels.py), its
    dividend line and, with `fund` (fundamentals/live.load()), its fundamentals score."""
    alerts: list[Alert] = []
    latest: pd.Timestamp | None = None
    franking = divs.load_franking()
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
        # the built-in entry rules, so a blocked signal always says why
        if cfg.kind == "golden_cross" and cfg.slope_bars and not last["up_ok"]:
            failed += (f"{cfg.slow}-{'week' if cfg.timeframe == 'weekly' else 'day'} avg not rising",)
        if "liquid" in sig.columns and not last["liquid"]:
            failed += (f"turnover < ${cfg.min_turnover / 1e3:,.0f}k/day",)

        def buy(**kw) -> Alert:
            a = Alert(action="BUY", **kw, **base)
            if not a.filtered_out:
                p = exit_plan(cfg, bars, close, d)
                a.sell_below, a.sell_rule, a.sell_days = p.price, p.rule, p.days
                if cfg.timeframe == "weekly":
                    a.risk_info = _risk_text(risk_levels(cfg, bars), close)
                if trade_size:
                    a.shares = int(trade_size // close) if close > 0 else None
                a.div_info = divs.info(daily, d, franking.get(t)).short()
                a.fund_info = (lic or {}).get(t) or fund_short(fund, t)   # LICs: discount to NTA instead
            return a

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
                alerts.append(buy())
            elif last["cross"] == 1:
                alerts.append(buy(filtered_out=True, failed=failed))
            continue

        # no position list: report every signal
        if last["long_entry"] or last["cross"] == 1:
            alerts.append(buy(filtered_out=not bool(last["long_entry"]), failed=failed))
            if cfg.allow_short and last["cross"] == 1:
                alerts.append(Alert(action="COVER", **base))
        elif last["cross"] == -1 or last["long_exit"]:
            alerts.append(Alert(action="SELL", **base))
            if cfg.allow_short:
                alerts.append(Alert(action="SHORT", filtered_out=not last["short_entry"], **base))
    order = {"BUY": 0, "SHORT": 1, "SELL": 2, "COVER": 3}
    alerts.sort(key=lambda a: (a.filtered_out, order[a.action], a.ticker))
    return alerts, latest


def _risk_text(r, close: float) -> str:
    parts = []
    for price, label in ((r.slow_avg, r.slow_label), (r.atr_stop, r.atr_label)):
        if price is not None and close > 0:
            parts.append(f"{label} {price:.3f} ({price / close - 1:+.1%})")
    return " | ".join(parts)


STAR = "\u2b50"
PAPER_FULL = "[paper full - signal still valid]"   # skipped only by the paper portfolio's slot limit
NORTH_STAR_PAIRS = {"daily_fast_wk_state": "weekly_long_state", "weekly_long_state": "daily_fast_wk_state"}
NORTH_STAR_DAYS = 28
NORTH_STAR_LEGEND = (f"{STAR} NORTH STAR = the daily trend and the weekly strategy both gave this stock a BUY within "
                     f"{NORTH_STAR_DAYS // 7} weeks. Backtest 2018+: those trend trades won 40% vs 31% for a lone signal, "
                     "avg +4.1% vs +2.4% - better odds, not a sure thing")


def tag_north_stars(batches: dict[str, list[Alert]], log: pd.DataFrame | None,
                    days: int = NORTH_STAR_DAYS) -> int:
    """Mark BUYs (taken or skipped) whose partner strategy (trend <-> weekly) also gave the same stock a BUY
    within `days` before this one: earlier in the signal log, or in this same scan. Returns how many were tagged."""
    past = None
    if log is not None and not log.empty:
        past = log[log["action"].isin(["BUY", "BUY_SKIPPED"])]
    n = 0
    for name, alerts in batches.items():
        partner = NORTH_STAR_PAIRS.get(name)
        if partner is None:
            continue
        what = "weekly" if "weekly" in partner else "daily trend"
        today = {a.ticker: a.bar_date for a in batches.get(partner, []) if a.action == "BUY" and not a.filtered_out}
        prev = past[past["strategy"] == partner] if past is not None else None
        for a in alerts:
            if a.action != "BUY" or a.filtered_out:
                continue
            when = today.get(a.ticker)
            if when is None and prev is not None:
                d = pd.Timestamp(a.bar_date)
                hit = prev[(prev["ticker"] == a.ticker) & (prev["bar_date"] >= d - pd.Timedelta(days=days))
                           & (prev["bar_date"] <= d)]
                if len(hit):
                    when = hit["bar_date"].max()
            if when is not None:
                a.north_star = f"{what} BUY {pd.Timestamp(when):%d %b} as well"
                n += 1
    return n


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
    if any(a.action == "BUY" for a in live):
        lines.append(summary(cfg) + ".")
        if any(a.fund_info.startswith("fund ") for a in live):
            lines.append(LEGEND + ".")
        if any(a.north_star for a in live):
            lines.append(NORTH_STAR_LEGEND + ".")
    footer = f"{n_scanned} tickers scanned"
    if n_held is not None:
        slots = f" of {max_positions} slots" if max_positions else ""
        footer += f", {n_held - sells + buys}{slots} in use after these signals"
    lines.append(footer + ". Act at the next open.")
    return title, "\n".join(lines)
