"""Your real trades: read from the REAL LIFE TRADES tab, checked against each strategy's exit rule.

The paper portfolio only sends SELLs for stocks it holds itself. Real trades often differ (a BUY the
paper portfolio skipped for lack of a slot, a different fill price or day), so every scan also reads
your own tab and, for each open row, works out from YOUR buy price and date:

  * the latest close, return and return vs the index
  * the close that would trigger the strategy's exit on the next bar, and how far away it is
  * whether today's close triggered that exit -> a "Your trades" SELL alert

Your tab is only read, never written. The results go to a separate tab, "Real trades tracking",
rebuilt every scan.

Columns (header row, any order, case doesn't matter): DATE, STOCK (ASX code, e.g. QBE), STRATEGY
(trend / reversal / weekly, anything else = your own pick with no exit rule), BUY PRICE, ACCOUNT,
STATUS (OPEN / CLOSED), SELL PRICE, SHARES, SELL DATE, COMMENT... (optional).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd

TAB = "REAL LIFE TRADES"
OUT_TAB = "Real trades tracking"
STRATEGY_WORDS = (("reversal", "reversal_daily_selloff"), ("weekly", "weekly_long_state"),
                  ("trend", "daily_fast_wk_state"), ("daily", "daily_fast_wk_state"))
LABEL = {"reversal_daily_selloff": "reversal", "weekly_long_state": "weekly", "weekly_long": "weekly",
         "daily_fast_wk_state": "trend"}
# company names people type -> ASX code (codes always work; this only catches common names)
ALIASES = {"challenger": "CGF", "global lithium": "GL1", "newmont": "NEM", "origin": "ORG", "origin energy": "ORG",
           "wisetech": "WTC", "seek": "SEK", "austal": "ASB", "dominos": "DMP", "domino's": "DMP",
           "graincorp": "GNC", "core lithium": "CXO", "car group": "CAR", "carsales": "CAR", "csl": "CSL",
           "bhp": "BHP", "qbe": "QBE", "nanosonics": "NAN", "netwealth": "NWL", "xero": "XRO"}


@dataclass
class RealTrade:
    row: int                       # sheet row number (1-based) for messages
    stock: str                     # as typed
    ticker: str | None
    date: pd.Timestamp | None
    strategy: str | None           # config name, None = own pick
    strategy_text: str
    buy: float | None
    account: str = ""
    status: str = "OPEN"
    sell: float | None = None
    shares: float | None = None
    sell_date: pd.Timestamp | None = None
    comment: str = ""
    problems: list[str] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        return not self.status.upper().startswith("CLOS")


def _num(s) -> float | None:
    s = re.sub(r"[$,\s]", "", str(s or ""))
    try:
        return float(s)
    except ValueError:
        return None


def _date(s) -> pd.Timestamp | None:
    s = str(s or "").strip()
    if not s:
        return None
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            continue
    return None


def resolve_ticker(stock: str, known: set[str]) -> str | None:
    s = stock.strip()
    code = s.upper().replace(".AX", "")
    if re.fullmatch(r"[A-Z0-9]{2,5}", code) and (not known or f"{code}.AX" in known):
        return f"{code}.AX"
    alias = ALIASES.get(re.sub(r"\s+(ltd|limited|group)$", "", s.lower()).strip())
    return f"{alias}.AX" if alias else None


def strategy_of(text: str) -> str | None:
    low = (text or "").lower()
    for word, name in STRATEGY_WORDS:
        if word in low:
            return name
    return None


def parse_rows(values: list[list[str]], known: set[str] | None = None) -> list[RealTrade]:
    """Sheet values (list of rows) -> trades. The header row is the first one with STOCK and BUY PRICE."""
    known = known or set()
    hdr_i = next((i for i, r in enumerate(values)
                  if {"stock", "buy price"} <= {str(c).strip().lower() for c in r}), None)
    if hdr_i is None:
        return []
    hdr = [str(c).strip().lower() for c in values[hdr_i]]

    def col(name, prefix=False):
        for i, h in enumerate(hdr):
            if h == name or (prefix and h.startswith(name)):
                return i
        return None
    idx = {k: col(k) for k in ("date", "stock", "strategy", "buy price", "account", "status", "sell price",
                               "shares", "sell date")}
    idx["comment"] = col("comment", prefix=True)
    out = []
    for n, r in enumerate(values[hdr_i + 1:], start=hdr_i + 2):
        get = lambda k: (str(r[idx[k]]).strip() if idx[k] is not None and idx[k] < len(r) else "")  # noqa: E731
        stock = get("stock")
        if not stock:
            continue
        t = RealTrade(row=n, stock=stock, ticker=resolve_ticker(stock, known), date=_date(get("date")),
                      strategy=strategy_of(get("strategy")), strategy_text=get("strategy"), buy=_num(get("buy price")),
                      account=get("account"), status=get("status").upper() or "OPEN", sell=_num(get("sell price")),
                      shares=_num(get("shares")), sell_date=_date(get("sell date")), comment=get("comment"))
        if t.ticker is None:
            t.problems.append(f"'{stock}' not recognised - use the ASX code")
        if t.date is None:
            t.problems.append("date missing or not dd/mm/yyyy")
        if t.buy is None:
            t.problems.append("buy price missing")
        if not t.is_open and t.sell is None:
            t.problems.append("closed but no sell price")
        out.append(t)
    return out


def read_tab(sheet_id: str, credentials: dict | str, client=None, name: str = TAB) -> list[list[str]] | None:
    """All values of your trades tab, or None if the tab doesn't exist."""
    from .sheets import sheet_id_from
    if client is None:
        import gspread
        info = json.loads(credentials) if isinstance(credentials, str) else credentials
        client = gspread.service_account_from_dict(info)
    sh = client.open_by_key(sheet_id_from(sheet_id))
    for ws in sh.worksheets():
        if ws.title.strip().lower() == name.strip().lower():
            return ws.get_all_values()
    return None


def evaluate(trades: list[RealTrade], store, settings, as_of: pd.Timestamp, log: pd.DataFrame | None = None,
             fund: dict | None = None) -> pd.DataFrame:
    """One row per trade with prices, returns, exit level and today's exit check."""
    from ..data.bars import make_bars
    from .levels import exit_plan
    from .scan import scan

    bench = store.load(settings.benchmark)
    bclose = make_bars(bench, "daily", as_of)["Close"] if bench is not None and not bench.empty else None
    rows = []
    for t in trades:
        cfg = settings.strategies.get(t.strategy) if t.strategy else None
        rec = {"row": t.row, "stock": t.ticker.replace(".AX", "") if t.ticker else t.stock, "ticker": t.ticker,
               "account": t.account, "strategy": LABEL.get(t.strategy, "own pick") if t.strategy else "own pick",
               "buy_date": t.date, "buy": t.buy, "shares": t.shares, "status": "open" if t.is_open else "closed",
               "last": None, "last_date": None, "ret": None, "pnl": None, "index_ret": None, "vs_index": None,
               "sell_below": None, "distance": None, "rule": "", "sell_today": "", "signal_date": None,
               "signal_price": None, "fill_vs_signal": None, "fund": None, "comment": t.comment,
               "problems": "; ".join(t.problems)}
        if fund and t.ticker in fund:
            rec["fund"] = round(fund[t.ticker].total)
        daily = store.load(t.ticker) if t.ticker else None
        if daily is None or daily.empty:
            if t.ticker:
                rec["problems"] = "; ".join(t.problems + ["no price data (not on the watchlist?)"])
            rows.append(rec)
            continue
        bars = make_bars(daily, "daily", as_of)
        end_px = t.sell if not t.is_open and t.sell else float(bars["Close"].iloc[-1])
        end_dt = t.sell_date if not t.is_open and t.sell_date is not None else bars.index[-1]
        rec["last"], rec["last_date"] = end_px, end_dt
        if t.buy:
            rec["ret"] = end_px / t.buy - 1
            if t.shares:
                rec["pnl"] = (end_px - t.buy) * t.shares
        if bclose is not None and t.date is not None:
            b0 = bclose[bclose.index <= t.date]
            b1 = bclose[bclose.index <= end_dt]
            if len(b0) and len(b1):
                rec["index_ret"] = float(b1.iloc[-1] / b0.iloc[-1] - 1)
                if rec["ret"] is not None:
                    rec["vs_index"] = rec["ret"] - rec["index_ret"]
        # the paper signal this trade followed: the latest logged BUY* for the stock on/before the buy date
        if log is not None and not log.empty and t.date is not None:
            lg = log[(log["ticker"] == t.ticker) & log["action"].astype(str).str.startswith("BUY")
                     & (pd.to_datetime(log["bar_date"]) <= t.date)]
            if t.strategy:
                lg = lg[lg["strategy"] == t.strategy] if (lg["strategy"] == t.strategy).any() else lg
            if len(lg):
                s = lg.sort_values("bar_date").iloc[-1]
                rec["signal_date"], rec["signal_price"] = pd.Timestamp(s["bar_date"]), float(s["price"])
                if t.buy:
                    rec["fill_vs_signal"] = t.buy / float(s["price"]) - 1
        if t.is_open and cfg is not None and cfg.kind != "combo" and t.buy and t.date is not None:
            tf_bars = make_bars(daily, cfg.timeframe, as_of)
            p = exit_plan(cfg, tf_bars, t.buy, t.date)
            rec["sell_below"], rec["rule"] = p.price, p.rule
            if p.price and rec["last"]:
                rec["distance"] = p.price / rec["last"] - 1
            # weekly strategies are only checked on a completed week (the Friday scan)
            if cfg.timeframe != "weekly" or bars.index[-1].weekday() == 4:
                alerts, _ = scan(store, [], cfg, as_of, benchmark=settings.benchmark,
                                 held={t.ticker: {"entry_date": t.date, "entry_price": t.buy}})
                sell = [a for a in alerts if a.action == "SELL" and a.ticker == t.ticker]
                if sell:
                    rec["sell_today"] = sell[0].reason
                elif cfg.kind == "golden_cross":
                    # the cross-down may have happened on an earlier day (or before you bought): keep
                    # flagging while the fast average is below the slow one
                    from ..signals.strategy import build_signals
                    _, sig = build_signals(daily, cfg, as_of, bench)
                    if len(sig) and sig["fast_ma"].iloc[-1] < sig["slow_ma"].iloc[-1]:
                        rec["sell_today"] = "trend already over (fast avg below slow)"
        rows.append(rec)
    return pd.DataFrame(rows)


def format_message(df: pd.DataFrame, as_of: pd.Timestamp) -> tuple[str, str]:
    when = as_of.strftime("%a %d %b %Y")
    if df.empty:
        return f"Your trades: none open - {when}", "No rows in the REAL LIFE TRADES tab."
    open_ = df[df["status"] == "open"]
    sells = open_[open_["sell_today"] != ""]
    title = f"Your trades: {len(sells)} SELL, {len(open_)} open - {when}"
    lines = []
    for r in sells.itertuples():
        why = "strategy exit signal" if r.sell_today == "signal" else r.sell_today
        ret = f"{r.ret:+.1%}" if pd.notna(r.ret) else ""
        lines.append(f"SELL {r.stock:<5} {r.last:8.3f}  {ret} on your {r.buy:.3f} ({r.account}) - {why}")
    if len(sells):
        lines.append("")
    for r in open_[open_["sell_today"] == ""].itertuples():
        ret = f"{r.ret:+6.1%}" if pd.notna(r.ret) else f"{'':6}"
        when = " for 5 days" if "days running" in str(r.rule) else (" on Friday" if r.strategy == "weekly" else "")
        lvl = (f"sells < {r.sell_below:.3f}{when} ({r.distance:+.1%})" if pd.notna(r.sell_below) and pd.notna(r.distance)
               else ("own pick - no exit rule" if r.strategy == "own pick" else "no exit level"))
        last = f"{r.last:8.3f}" if pd.notna(r.last) else f"{'-':>8}"
        lines.append(f"{r.stock:<5} {r.strategy:<8} {last} {ret}  {lvl}")
    probs = df[df["problems"] != ""]
    if len(probs):
        lines.append("")
        lines += [f"Row {r.row} ({r.stock}): {r.problems}" for r in probs.itertuples()]
    lines.append("\nReturns are from your buy price; exits are each strategy's rule from your buy date.")
    return title, "\n".join(lines)


TRACK_COLUMNS = {"stock": "Stock", "account": "Account", "strategy": "Strategy", "status": "Status",
                 "buy_date": "Buy date", "buy": "Buy price", "shares": "Shares", "last": "Last / sell price",
                 "ret": "Return", "pnl": "Profit $", "index_ret": "Index same period", "vs_index": "vs index",
                 "sell_below": "Sells if close below", "distance": "Distance to exit", "rule": "Exit rule",
                 "sell_today": "SELL today", "signal_date": "Paper signal date", "signal_price": "Paper signal price",
                 "fill_vs_signal": "Your fill vs signal", "fund": "Fund score", "comment": "Your comment",
                 "problems": "Check this row"}


def tracking_tab(df: pd.DataFrame, updated: str):
    from .sheets import _table
    d = df.copy()
    if not d.empty:
        d["_o"] = (d["status"] != "open").astype(int)
        d = d.sort_values(["_o", "strategy", "stock"]).drop(columns="_o")
        d["pnl"] = d["pnl"].map(lambda v: round(v, 2) if v is not None and v == v else None)
    n_open = int((df["status"] == "open").sum()) if not df.empty else 0
    pre = [["Real trades tracking"], [f"Updated {updated}"],
           [f"{n_open} open. Read from your '{TAB}' tab (never changed). Returns from your buy price; "
            "exit level = each strategy's rule from your buy date. 'own pick' rows have no exit rule."]]
    return _table(OUT_TAB, d, TRACK_COLUMNS, pct=["ret", "index_ret", "vs_index", "distance", "fill_vs_signal"],
                  price=["buy", "last", "sell_below", "signal_price"], preamble=pre,
                  empty_note=f"No trades found in the '{TAB}' tab.")
