"""Holdings watch: a daily check of every stock you own for a PEXA-type shock drop.

What's watched: every stock in your MY HOLDINGS tab (long-term holds, super, anything not bought on a
signal) plus every open row of your REAL LIFE TRADES tab. Both tabs are only read, never written.

MY HOLDINGS columns (header row, any order, case doesn't matter): STOCK (ASX code) is the only one
needed; ACCOUNT, SHARES, BUY PRICE and NOTES are optional.

Alerts on the latest daily bar (research log finding 16, `analysis/shock_drop_study.txt`):
  SHOCK      the close fell 8%+ on 3x+ its normal volume (20-day median). Watch the next day.
  DAY 2      the day after a shock, it closed lower again. Since 2018, stocks that were in an uptrend
             and did this lagged the index by ~14% over the next year (no dividend: ~27%).
  TREND      the 20-day EMA crossed below the 50-day EMA (the trend strategy's sell rule). Only for
             MY HOLDINGS and 'own pick' trades - strategy trades already get their own SELL alerts.
Shorting these didn't pay reliably in the tests; the point is to get out of what you hold.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TAB = "MY HOLDINGS"
OUT_TAB = "Holdings watch"
SHOCK_DROP = 0.08
SHOCK_VOLUME = 3.0

# 2018+ results from the shock-drop study, used in the DAY 2 message
HISTORY = {
    ("up", False): "since 2018, uptrend stocks with no dividend that fell again on day 2 were a median "
                   "-20% a year later (-27% vs the index; 65 cases)",
    ("up", True): "since 2018, uptrend stocks that fell again on day 2 lagged the index by a median "
                  "14% over the next year (177 cases)",
    ("other", None): "since 2018, shock drops lagged the index by a median 9% over the next year (791 cases)",
}


@dataclass
class Holding:
    ticker: str
    stock: str                                       # as typed
    accounts: list[str] = field(default_factory=list)
    shares: float | None = None
    buy: float | None = None
    notes: str = ""
    sources: list[str] = field(default_factory=list)  # "holdings" and/or "trades"
    own_pick: bool = True                             # False = every row is a strategy trade
    problems: list[str] = field(default_factory=list)


def _num(s) -> float | None:
    s = re.sub(r"[$,\s]", "", str(s or ""))
    try:
        return float(s)
    except ValueError:
        return None


def _code(stock: str) -> str | None:
    from .real_trades import ALIASES
    s = stock.strip()
    code = s.upper().replace(".AX", "")
    if re.fullmatch(r"[A-Z0-9]{2,5}", code):
        return f"{code}.AX"
    alias = ALIASES.get(re.sub(r"\s+(ltd|limited|group)$", "", s.lower()).strip())
    return f"{alias}.AX" if alias else None


def parse_holdings(values: list[list[str]] | None) -> list[Holding]:
    """MY HOLDINGS tab values -> holdings. The header row is the first one with a STOCK column."""
    if not values:
        return []
    hdr_i = next((i for i, r in enumerate(values) if "stock" in {str(c).strip().lower() for c in r}), None)
    if hdr_i is None:
        return []
    hdr = [str(c).strip().lower() for c in values[hdr_i]]

    def col(*names):
        return next((i for i, h in enumerate(hdr) if h in names), None)
    ix = {"stock": col("stock"), "account": col("account"), "shares": col("shares"),
          "buy": col("buy price", "price", "avg price", "cost"), "notes": col("notes", "note", "comment")}
    out = []
    for r in values[hdr_i + 1:]:
        get = lambda k: (str(r[ix[k]]).strip() if ix[k] is not None and ix[k] < len(r) else "")  # noqa: E731
        stock = get("stock")
        if not stock:
            continue
        t = _code(stock)
        h = Holding(ticker=t or stock, stock=stock, accounts=[get("account")] if get("account") else [],
                    shares=_num(get("shares")), buy=_num(get("buy")), notes=get("notes"), sources=["holdings"])
        if t is None:
            h.problems.append(f"'{stock}' not recognised - use the ASX code")
        out.append(h)
    return out


def combine(holdings: list[Holding], trades: list | None) -> list[Holding]:
    """One entry per stock: MY HOLDINGS rows plus open REAL LIFE TRADES rows."""
    by: dict[str, Holding] = {}
    for h in holdings:
        if h.ticker in by:
            o = by[h.ticker]
            o.accounts += [a for a in h.accounts if a not in o.accounts]
            o.shares = (o.shares or 0) + (h.shares or 0) or None
            o.notes = "; ".join(x for x in (o.notes, h.notes) if x)
        else:
            by[h.ticker] = h
    for t in trades or []:
        if not t.is_open or t.ticker is None:
            continue
        own = t.strategy is None
        if t.ticker in by:
            o = by[t.ticker]
            if t.account and t.account not in o.accounts:
                o.accounts.append(t.account)
            if "trades" not in o.sources:
                o.sources.append("trades")
            if "holdings" not in o.sources:
                o.own_pick = o.own_pick and own
        else:
            by[t.ticker] = Holding(ticker=t.ticker, stock=t.stock, accounts=[t.account] if t.account else [],
                                   shares=t.shares, buy=t.buy, sources=["trades"], own_pick=own)
    return list(by.values())


def check(daily: pd.DataFrame | None, as_of: pd.Timestamp) -> dict:
    """Today's status and alerts for one stock (daily bars up to `as_of`)."""
    from ..data.bars import adjust
    from ..dividends import dividend_history
    from ..signals.indicators import moving_average

    out = {"last": None, "last_date": None, "chg": None, "volx": None, "chg_1m": None, "trend": "",
           "uptrend": None, "payer": None, "alert": "", "detail": ""}
    if daily is None or daily.empty:
        return out
    d0 = daily[daily.index <= as_of]
    if len(d0) < 60:
        return out
    d = adjust(d0)
    c, v = d["Close"], d0["Volume"].astype(float)
    chg = c.pct_change()
    volx = v / v.rolling(20, min_periods=10).median().shift(1)
    e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
    s200 = moving_average(c, 200, "sma")
    divs = dividend_history(d0)
    out.update(last=float(c.iloc[-1]), last_date=c.index[-1], chg=float(chg.iloc[-1]),
               volx=float(volx.iloc[-1]) if np.isfinite(volx.iloc[-1]) else None,
               chg_1m=float(c.iloc[-1] / c.iloc[-22] - 1) if len(c) > 22 else None,
               trend="up" if e20.iloc[-1] > e50.iloc[-1] else "down",
               payer=bool(len(divs) and (divs.index > c.index[-1] - pd.Timedelta(days=365)).any()))

    def shock(i):
        return bool(chg.iloc[i] <= -SHOCK_DROP and np.isfinite(volx.iloc[i]) and volx.iloc[i] >= SHOCK_VOLUME)

    def was_up(i):   # in an uptrend the day before the shock
        return bool(c.iloc[i - 1] > s200.iloc[i - 1] and e20.iloc[i - 1] > e50.iloc[i - 1]) if pd.notna(s200.iloc[i - 1]) else False

    ctx = lambda up: ("was in an uptrend" if up else "was not in an uptrend") + (", pays a dividend" if out["payer"] else ", no dividend")  # noqa: E731
    if shock(-1):
        up = was_up(-1)
        out["uptrend"] = up
        out["alert"] = "SHOCK"
        out["detail"] = (f"fell {abs(chg.iloc[-1]):.1%} on {volx.iloc[-1]:.1f}x normal volume ({ctx(up)}). "
                         "Check the news; if it closes lower again tomorrow, history says get out.")
    elif len(c) > 2 and shock(-2):
        up = was_up(-2)
        out["uptrend"] = up
        if chg.iloc[-1] < 0:
            key = ("up", False) if up and not out["payer"] else (("up", True) if up else ("other", None))
            out["alert"] = "DAY 2"
            out["detail"] = (f"fell again on day 2 ({chg.iloc[-1]:.1%}; {chg.iloc[-2]:.1%} on "
                             f"{volx.iloc[-2]:.1f}x volume yesterday, {ctx(up)}). {HISTORY[key][0].upper() + HISTORY[key][1:]}. "
                             "Consider selling at the open.")
        else:
            out["detail"] = f"held up on day 2 ({chg.iloc[-1]:+.1%}) after yesterday's {chg.iloc[-2]:.1%} shock drop"
    if not out["alert"] and len(c) > 2 and e20.iloc[-1] < e50.iloc[-1] and e20.iloc[-2] >= e50.iloc[-2]:
        out["alert"] = "TREND"
        out["detail"] = (f"the 20-day average crossed below the 50-day today (the trend strategy's sell rule); "
                         f"{out['chg_1m']:+.1%} over the last month" if out["chg_1m"] is not None else
                         "the 20-day average crossed below the 50-day today (the trend strategy's sell rule)")
    return out


def evaluate(holdings: list[Holding], store, as_of: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for h in holdings:
        rec = {"stock": h.ticker.replace(".AX", ""), "ticker": h.ticker, "accounts": ", ".join(h.accounts),
               "shares": h.shares, "buy": h.buy, "source": " + ".join(h.sources), "own_pick": h.own_pick,
               "notes": h.notes, "problems": "; ".join(h.problems)}
        daily = store.load(h.ticker) if not h.problems else None
        st = check(daily, as_of)
        if st["alert"] == "TREND" and not h.own_pick:
            st["alert"], st["detail"] = "", ""          # strategy trades get the strategy's own SELL alert
        rec.update(st)
        if daily is None and not h.problems:
            rec["problems"] = "no price data - check the code"
        if rec["buy"] and rec["last"]:
            rec["ret"] = rec["last"] / rec["buy"] - 1
        else:
            rec["ret"] = None
        rows.append(rec)
    return pd.DataFrame(rows)


ORDER = {"SHOCK": 0, "DAY 2": 1, "TREND": 2, "": 3}


def format_message(df: pd.DataFrame, as_of: pd.Timestamp) -> tuple[str, str]:
    when = as_of.strftime("%a %d %b %Y")
    if df.empty:
        return f"Holdings watch: nothing to watch - {when}", (f"No stocks found. Add a '{TAB}' tab with a STOCK "
                                                             "column (and open rows in REAL LIFE TRADES).")
    al = df[df["alert"] != ""].copy()
    title = f"Holdings watch: {len(al)} alert{'s' if len(al) != 1 else ''}, {len(df)} stocks - {when}"
    lines = []
    if len(al):
        al["_o"] = al["alert"].map(ORDER)
        for r in al.sort_values("_o").itertuples():
            acct = f" ({r.accounts})" if r.accounts else ""
            lines.append(f"{r.alert}: {r.stock}{acct} {r.last:.3f} - {r.detail}")
        lines.append("")
    rest = df[df["alert"] == ""]
    for r in rest.sort_values("stock").itertuples():
        if pd.isna(r.last):
            continue
        day = f"{r.chg:+6.1%}" if pd.notna(r.chg) else f"{'':6}"
        m1 = f"{r.chg_1m:+6.1%}" if pd.notna(r.chg_1m) else f"{'':6}"
        note = f"  ({r.detail})" if r.detail else ""
        lines.append(f"{r.stock:<5} {r.last:8.3f} day {day}  1m {m1}  trend {r.trend}{note}")
    probs = df[df["problems"] != ""]
    if len(probs):
        lines.append("")
        lines += [f"{r.stock}: {r.problems}" for r in probs.itertuples()]
    lines.append("\nSHOCK = fell 8%+ on 3x+ normal volume. DAY 2 = fell again the next day. "
                 "TREND = 20-day avg crossed below the 50-day (own holdings only).")
    return title, "\n".join(lines)


COLUMNS = {"stock": "Stock", "accounts": "Account(s)", "source": "From", "last": "Last", "chg": "Day",
           "volx": "Volume vs normal", "chg_1m": "1 month", "trend": "Trend (20/50 EMA)", "payer": "Pays dividend",
           "buy": "Your price", "ret": "Return", "alert": "ALERT", "detail": "Detail", "notes": "Your notes",
           "problems": "Check this row"}


def watch_tab(df: pd.DataFrame, updated: str):
    from .sheets import _table
    d = df.copy()
    if not d.empty:
        d["_o"] = d["alert"].map(ORDER)
        d = d.sort_values(["_o", "stock"]).drop(columns="_o")
        d["volx"] = d["volx"].map(lambda v: round(v, 1) if v is not None and v == v else None)
        d["payer"] = d["payer"].map(lambda v: "" if v is None or v != v else ("yes" if v else "no"))
    pre = [["Holdings watch"], [f"Updated {updated}"],
           [f"Every stock in your '{TAB}' tab plus open REAL LIFE TRADES rows (both only read). "
            "SHOCK = fell 8%+ on 3x+ normal volume; DAY 2 = fell again the next day; TREND = 20-day avg "
            "crossed below the 50-day."]]
    return _table(OUT_TAB, d, COLUMNS, pct=["chg", "chg_1m", "ret"], price=["last", "buy"], preamble=pre,
                  empty_note=f"No stocks found - add a '{TAB}' tab with a STOCK column.")

