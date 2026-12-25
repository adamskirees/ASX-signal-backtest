"""Friday "best of the week": every trend and weekly BUY of the past week, taken by the paper portfolio or
skipped because its slots were full, ranked the way real trades are picked - North Star first, then a blend
of the momentum score and the fundamentals score. It reads the signal log, so it never changes the paper
portfolio or its results."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .. import dividends as divs
from ..fundamentals.live import FundInfo
from .scan import NORTH_STAR_DAYS, STAR

STRATS = {"daily_fast_wk_state": "trend", "weekly_long_state": "weekly"}
RANK_RE = re.compile(r"rank (\d+), score ([0-9.]+)")
NO_FILE = 45.0          # fundamentals stand-in for ranking only, a little below the middle
SPECULATIVE = 1.0       # a price under $1 is flagged as speculative
STAR_BONUS = 15.0       # points for a North Star
SPEC_PENALTY = 15.0     # points off for a price under $1
LEGEND = (f"Ranked by points: 50 x momentum score + half the fundamentals score (no file counts as {NO_FILE:.0f}), "
          f"+{STAR_BONUS:.0f} for a {STAR} North Star, -{SPEC_PENALTY:.0f} if under $1. Includes BUYs the paper "
          "portfolio skipped because its slots were full.")


@dataclass
class Pick:
    ticker: str
    signals: list[str] = field(default_factory=list)   # e.g. ["trend #1 07 Dec", "weekly #1 11 Dec"]
    first_date: pd.Timestamp | None = None
    first_price: float | None = None
    score: float = 0.0
    in_paper: bool = False
    star: bool = False
    fund: FundInfo | None = None
    close: float | None = None
    yield_: float | None = None
    lic: bool = False

    @property
    def since(self) -> float | None:
        if self.close and self.first_price:
            return self.close / self.first_price - 1
        return None

    @property
    def rank_value(self) -> float:
        f = self.fund.total if self.fund else NO_FILE
        pts = 50 * self.score + 0.5 * f + (STAR_BONUS if self.star else 0)
        if self.close is not None and self.close < SPECULATIVE:
            pts -= SPEC_PENALTY
        return pts

    def line(self, n: int) -> str:
        star = f"{STAR} " if self.star else ""
        px = f"${self.close:,.3f}" if self.close is not None else "?"
        move = (f" (signal ${self.first_price:,.3f} on {self.first_date:%d %b}, {self.since:+.1%})"
                if self.since is not None else "")
        bits = [" + ".join(self.signals), f"score {self.score:.2f}"]
        bits.append(self.fund.short().replace("fund ", "fund ", 1) if self.fund else "fund: no file yet")
        if self.yield_:
            bits.append(f"yield {self.yield_:.1%}")
        flags = []
        if self.lic:
            flags.append("LIC")
        if self.close is not None and self.close < SPECULATIVE:
            flags.append("under $1, speculative")
        flags.append("in paper portfolio" if self.in_paper else "paper full")
        return (f"{n}. {star}{self.ticker} {px}{move}\n"
                f"      {' | '.join(bits)}\n"
                f"      [{', '.join(flags)}]")


def _lics(path: Path | str = "config/lics.txt") -> set[str]:
    p = Path(path)
    if not p.exists():
        return set()
    out = set()
    for raw in p.read_text().splitlines():
        code = raw.split("#")[0].strip().upper()
        if code:
            out.add(code if code.endswith(".AX") else f"{code}.AX")
    return out


def picks(log: pd.DataFrame, as_of: pd.Timestamp, fund: dict[str, FundInfo] | None = None, store=None,
          days: int = 7, lics: set[str] | None = None) -> list[Pick]:
    """The past `days` of trend / weekly BUYs (taken or skipped), one Pick per stock, best first."""
    if log is None or log.empty:
        return []
    as_of = pd.Timestamp(as_of)
    buys = log[log["strategy"].isin(STRATS) & log["action"].isin(["BUY", "BUY_SKIPPED"])].copy()
    buys["bar_date"] = pd.to_datetime(buys["bar_date"])
    # a holiday Friday: the weekly bar is dated Friday though the last trading day (as_of) was Thursday
    near = buys.loc[(buys["bar_date"] > as_of) & (buys["bar_date"] <= as_of + pd.Timedelta(days=3)), "bar_date"]
    end = max(as_of, near.max()) if len(near) else as_of
    lo = end - pd.Timedelta(days=days)
    buys = buys[buys["bar_date"] <= end]
    week = buys[buys["bar_date"] > lo].sort_values("bar_date")
    lics = _lics() if lics is None else lics
    out = []
    for t, g in week.groupby("ticker", sort=False):
        p = Pick(ticker=t, first_date=g["bar_date"].iloc[0], first_price=float(g["price"].iloc[0]), lic=t in lics)
        for r in g.itertuples():
            m = RANK_RE.search(str(r.reason))
            rank = f" #{m.group(1)}" if m else ""
            p.signals.append(f"{STRATS[r.strategy]}{rank} {r.bar_date:%d %b}")
            if m:
                p.score = max(p.score, float(m.group(2)))
            p.in_paper |= r.action == "BUY"
        # North Star: trend and weekly BUYs for this stock within NORTH_STAR_DAYS of each other, one in this week
        mine = buys[(buys["ticker"] == t) & (buys["bar_date"] > lo - pd.Timedelta(days=NORTH_STAR_DAYS))]
        tr = mine.loc[mine["strategy"] == "daily_fast_wk_state", "bar_date"]
        wk = mine.loc[mine["strategy"] == "weekly_long_state", "bar_date"]
        p.star = any(abs((a - b).days) <= NORTH_STAR_DAYS and max(a, b) > lo for a in tr for b in wk)
        kinds = set(g["strategy"])
        if p.star and "daily_fast_wk_state" not in kinds:     # show the partner signal from before this week
            a = max(x for x in tr if any(abs((x - b).days) <= NORTH_STAR_DAYS for b in wk))
            p.signals.insert(0, f"trend {a:%d %b}")
        if p.star and "weekly_long_state" not in kinds:
            b = max(x for x in wk if any(abs((a - x).days) <= NORTH_STAR_DAYS for a in tr))
            p.signals.insert(0, f"weekly {b:%d %b}")
        p.fund = (fund or {}).get(t)
        if store is not None:
            d = store.load(t)
            if d is not None and not d.empty:
                d = d[d.index <= end]
                if not d.empty:
                    p.close = float(d["Close"].iloc[-1])
                    try:
                        p.yield_ = divs.info(d, d.index[-1]).trailing_yield
                    except Exception:  # noqa: BLE001 - a dividend hiccup must not stop the list
                        p.yield_ = None
        out.append(p)
    return sorted(out, key=lambda p: p.rank_value, reverse=True)


def format_message(ps: list[Pick], as_of: pd.Timestamp, top: int = 10) -> tuple[str, str]:
    as_of = pd.Timestamp(as_of)
    if not ps:
        return (f"Best signals this week: none - week to {as_of:%a %d %b %Y}",
                "No trend or weekly BUY signals in the past week.")
    stars = sum(p.star for p in ps)
    title = (f"Best signals this week: top {min(top, len(ps))} of {len(ps)}"
             f"{f' ({stars} {STAR})' if stars else ''} - week to {as_of:%a %d %b %Y}")
    body = "\n".join(p.line(i + 1) for i, p in enumerate(ps[:top]))
    return title, body + "\n\n" + LEGEND
