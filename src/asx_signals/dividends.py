"""Dividends worked out from the price data we already store, plus franking from a file you keep.

Yahoo's Close is split-adjusted only, AdjClose is split- AND dividend-adjusted. On an ex-dividend
date the ratio AdjClose/Close steps up, and the size of the step gives the cash dividend:

    dividend on ex-date d  =  Close[d-1] * (1 - f[d-1] / f[d])      where f = AdjClose / Close

From that history:
  * trailing yield     = cash dividends with ex-dates in the last 12 months / latest close
  * next ex-date (est) = the earliest of last year's ex-dates moved forward a year that is still
                         ahead, so each company's own cycle (Feb/Aug, banks May/Nov, ...) is used
  * franking           = config/franking.csv (ticker, franking_pct 0-100), filled in by you.
                         Grossed-up yield = cash yield x (1 + franking x 30/70), using the 30%
                         company tax rate. Blank = unknown, and the cash yield is shown alone.

These are estimates for decision-making, not announcements: check the company's ASX
announcements for the actual dates and amounts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import CONFIG_DIR

MIN_STEP = 0.001          # ignore AdjClose/Close wiggles under 0.1% (rounding, not a dividend)
WINDOW_DAYS = 92          # "dividend window": next ex-date within ~3 months
TAX_RATE = 0.30


def dividend_history(daily: pd.DataFrame) -> pd.Series:
    """Cash dividend per share (split-adjusted) indexed by ex-date."""
    if daily is None or daily.empty or "AdjClose" not in daily:
        return pd.Series(dtype=float)
    d = daily[["Close", "AdjClose"]].dropna()
    d = d[(d["Close"] > 0) & (d["AdjClose"] > 0)]
    f = d["AdjClose"] / d["Close"]
    step = 1 - f.shift(1) / f
    hit = (step > MIN_STEP) & (step < 0.5)
    div = (d["Close"].shift(1) * step)[hit]
    return div.rename("dividend")


@dataclass
class DividendInfo:
    trailing_yield: float | None     # cash, last 12 months
    gross_yield: float | None        # with franking credits (None if franking unknown)
    franking: float | None           # 0..1
    next_ex: pd.Timestamp | None     # estimated
    next_amount: float | None        # estimated (last year's equivalent dividend)
    days_to_next: int | None
    payments_per_year: int

    @property
    def in_window(self) -> bool:
        return self.days_to_next is not None and 0 <= self.days_to_next <= WINDOW_DAYS

    def short(self) -> str:
        """e.g. 'yield 5.2% (gross 7.4%) | next ex-div ~Feb 2027 (4 mo)'"""
        if not self.trailing_yield:
            return "no dividend in the last 12 months"
        s = f"yield {self.trailing_yield:.1%}"
        if self.gross_yield is not None:
            s += f" (gross {self.gross_yield:.1%})"
        if self.next_ex is not None:
            months = max(round(self.days_to_next / 30.4), 0)
            s += f" | next ex-div ~{self.next_ex:%b %Y} ({months} mo)"
            if self.in_window:
                s += " *window*"
        return s


def info(daily: pd.DataFrame, as_of: pd.Timestamp, franking: float | None = None) -> DividendInfo:
    as_of = pd.Timestamp(as_of)
    hist = dividend_history(daily)
    hist = hist[hist.index <= as_of]
    d = daily[daily.index <= as_of] if daily is not None and not daily.empty else daily
    if d is None or d.empty or not len(hist):
        return DividendInfo(0.0 if d is not None and not d.empty else None, None, franking, None, None, None, 0)
    close = float(d["Close"].iloc[-1])
    last12 = hist[hist.index > as_of - pd.Timedelta(days=365)]
    ty = float(last12.sum() / close) if close > 0 else None
    gross = ty * (1 + franking * TAX_RATE / (1 - TAX_RATE)) if ty is not None and franking is not None else None

    # move last year's ex-dates forward a year and take the first one still ahead; if last year has
    # none ahead (e.g. a skipped dividend), fall back to the year before
    cands = []
    for years, window in ((1, 400), (2, 760)):
        recent = hist[hist.index > as_of - pd.Timedelta(days=window)]
        cands = [(dt + pd.DateOffset(years=years), amt) for dt, amt in recent.items()
                 if dt + pd.DateOffset(years=years) > as_of]
        if cands:
            break
    nxt, amount = (min(cands, key=lambda x: x[0]) if cands else (None, None))
    if nxt is not None and (nxt - as_of).days > 400:
        nxt, amount = None, None
    return DividendInfo(ty, gross, franking, nxt, amount, (nxt - as_of).days if nxt is not None else None,
                        payments_per_year=len(last12))


def load_franking(path: Path | str | None = None) -> dict[str, float]:
    """ticker -> franking fraction (0..1). Blank or missing rows are unknown."""
    p = Path(path) if path else CONFIG_DIR / "franking.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, comment="#", dtype=str).fillna("")
    out = {}
    for r in df.itertuples(index=False):
        t, v = str(r[0]).strip().upper(), str(r[1]).strip().rstrip("%")
        if not t or not v:
            continue
        if not t.endswith(".AX"):
            t += ".AX"
        try:
            x = float(v)
        except ValueError:
            continue
        out[t] = x / 100 if x > 1 else x
    return out
