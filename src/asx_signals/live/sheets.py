"""Mirror the live signal log into a Google Sheet after each scan.

Four tabs are rebuilt from scratch every run (the log on the backtest-results branch is the
master copy, so the sheet can always be regenerated):

  Summary          one row per strategy: open / closed positions, win rate, average return, vs index
  Open positions   every paper position still open, marked to the latest close, with the closing
                   price that would trigger its exit on the next bar
  Closed trades    finished paper trades with their exit reason
  Signals          every logged row (BUY, SELL, BUY_FILTERED, BUY_SKIPPED), newest first
  Radar            stocks set up for the reversal BUY but not triggered yet, with the trigger price

Any other tabs you add yourself are left alone.

Setup (one-off): a Google service account with the Sheets API enabled, the sheet shared with the
service account's email as Editor, and two environment variables / GitHub secrets:
  GOOGLE_SERVICE_ACCOUNT_JSON   the whole JSON key file
  GOOGLE_SHEET_ID               the id from the sheet's URL (the full URL also works)
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd

SUMMARY, OPEN, CLOSED, SIGNALS, RADAR = "Summary", "Open positions", "Closed trades", "Signals", "Radar"
TAB_ORDER = [SUMMARY, OPEN, RADAR, CLOSED, SIGNALS]
PCT = "+0.0%;-0.0%;0.0%"
PRICE = "0.000"


@dataclass
class Tab:
    name: str
    rows: list[list]                 # everything written, preamble + header + body
    header_row: int = 0              # 0-based index of the column-header row
    pct_cols: list[int] = field(default_factory=list)
    price_cols: list[int] = field(default_factory=list)

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=1)


def _cell(v):
    """Turn pandas/numpy values into something the Sheets API accepts."""
    if v is None:
        return ""
    if isinstance(v, (pd.Timestamp, datetime)):
        return "" if pd.isna(v) else v.strftime("%Y-%m-%d")
    if isinstance(v, date):
        return v.isoformat()
    if hasattr(v, "item"):          # numpy scalar
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return ""
    if v is pd.NaT:
        return ""
    return v


def _table(name: str, df: pd.DataFrame, columns: dict[str, str], pct=(), price=(),
           preamble: list[list] | None = None, empty_note: str = "") -> Tab:
    """columns maps source column -> heading, in display order."""
    pre = [list(r) for r in (preamble or [])]
    header = list(columns.values())
    body = [[_cell(v) for v in row] for row in df[list(columns)].itertuples(index=False)] if not df.empty else []
    if not body and empty_note:
        body = [[empty_note]]
    keys = list(columns)
    return Tab(name, pre + [header] + body, header_row=len(pre),
               pct_cols=[keys.index(c) for c in pct], price_cols=[keys.index(c) for c in price])


def _days(a, b) -> float:
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return float("nan")
    return float((pd.Timestamp(b) - pd.Timestamp(a)).days)


def _summary_row(rows: list, label: str, o: pd.DataFrame, c: pd.DataFrame, lg: pd.DataFrame) -> None:
    o = o if o is not None else pd.DataFrame()
    c = c if c is not None else pd.DataFrame()
    rows.append({
        "strategy": label,
        "open": len(o),
        "open_avg": o["return"].mean() if len(o) else float("nan"),
        "open_vs": o["vs_index"].mean() if len(o) else float("nan"),
        "closed": len(c),
        "win_rate": (c["return"] > 0).mean() if len(c) else float("nan"),
        "closed_avg": c["return"].mean() if len(c) else float("nan"),
        "closed_vs": c["vs_index"].mean() if len(c) else float("nan"),
        "avg_days": c["days_held"].mean() if len(c) else float("nan"),
        "buys": int((lg["action"] == "BUY").sum()),
        "skipped": int((lg["action"] == "BUY_SKIPPED").sum()),
        "filtered": int((lg["action"] == "BUY_FILTERED").sum()),
        "first": lg["bar_date"].min() if len(lg) else None,
    })


def _div_cols(df: pd.DataFrame, dividends: dict | None) -> pd.DataFrame:
    """Add yield / gross yield / next ex-div columns from {ticker: dividends.DividendInfo}."""
    dv = dividends or {}
    get = lambda t, a: getattr(dv[t], a) if t in dv else None  # noqa: E731
    df["div_yield"] = [get(t, "trailing_yield") for t in df["ticker"]]
    df["gross_yield"] = [get(t, "gross_yield") for t in df["ticker"]]
    df["next_ex"] = [get(t, "next_ex") for t in df["ticker"]]
    df["div_window"] = ["yes" if t in dv and dv[t].in_window else "" for t in df["ticker"]]
    return df


DIV_COLUMNS = {"div_yield": "Yield (12m)", "gross_yield": "Gross yield (franked)",
               "next_ex": "Next ex-div (est.)", "div_window": "Within 3 months"}
FUND_COLUMNS = {"fund_score": "Fund score", "fund_detail": "Fund detail (Q/G/S/V, F-score)"}


def _fund_cols(df: pd.DataFrame, fund: dict | None) -> pd.DataFrame:
    """Add the fundamentals score from {ticker: fundamentals.live.FundInfo}."""
    f = fund or {}
    df["fund_score"] = [round(f[t].total) if t in f else ("no file" if f else "") for t in df["ticker"]]
    df["fund_detail"] = [f[t].detail() + (" (results overdue)" if f[t].stale else "") if t in f else ""
                         for t in df["ticker"]]
    return df


def build_tabs(log: pd.DataFrame, record: pd.DataFrame, updated: str, index_name: str,
               exit_levels: dict | None = None, dividends: dict | None = None,
               fund: dict | None = None) -> list[Tab]:
    """log = signal log (tracker.load_log); record = tracker.track_record output;
    exit_levels = {(strategy, ticker): (price, rule[, trend gap])} for open positions (see levels.py)."""
    rec = record.copy() if record is not None else pd.DataFrame()
    if not rec.empty:
        if "origin" not in rec:
            rec["origin"] = "live"
        rec = _div_cols(rec, dividends)
        rec = _fund_cols(rec, fund)
        rec["days_held"] = [_days(a, b) for a, b in zip(rec["entry_date"], rec["exit_date"])]
        lv = exit_levels or {}
        rec["sell_below"] = [lv.get((s, t), (None, ""))[0] for s, t in zip(rec["strategy"], rec["ticker"])]
        rec["exit_rule"] = [lv.get((s, t), (None, ""))[1] for s, t in zip(rec["strategy"], rec["ticker"])]
        rec["trend_gap"] = [(lv.get((s, t)) or (None, "", None))[2] if len(lv.get((s, t)) or ()) > 2 else None
                            for s, t in zip(rec["strategy"], rec["ticker"])]
        rec["distance"] = [b / px - 1 if b and px and px == px else float("nan")
                           for b, px in zip(rec["sell_below"], rec["exit_price"])]
    opened = rec[rec["status"] == "open"] if not rec.empty else rec
    closed = rec[rec["status"] == "closed"] if not rec.empty else rec

    # ---- Summary: one row per strategy; if some positions were seeded from the backtest, a second
    # row counts only the signals that were actually sent live
    strategies = sorted(set(log["strategy"]) | (set(rec["strategy"]) if not rec.empty else set()))
    seeded_log = log["reason"].astype(str).str.startswith("seeded") if not log.empty else pd.Series(dtype=bool)
    has_seeded = bool(seeded_log.any()) if len(seeded_log) else False
    rows = []
    for s in strategies + ["All strategies"]:
        for live_only in ((False, True) if has_seeded else (False,)):
            def pick(d, s=s, live_only=live_only, is_log=False):
                if d is None or d.empty:
                    return d
                out = d if s == "All strategies" else d[d["strategy"] == s]
                if live_only:
                    keep = ~out["reason"].astype(str).str.startswith("seeded") if is_log else out["origin"] == "live"
                    out = out[keep]
                return out
            if live_only and s != "All strategies" and not (log[(log["strategy"] == s)]["reason"].astype(str)
                                                           .str.startswith("seeded").any()):
                continue
            o, c, lg = pick(opened), pick(closed), pick(log, is_log=True)
            _summary_row(rows, f"{s} - live signals only" if live_only else s, o, c, lg)
    first = log["bar_date"].min() if not log.empty else None
    last = log["bar_date"].max() if not log.empty else None
    preamble = [
        ["ASX signals - live paper track record"],
        [f"Updated {updated}"],
        [f"Signals logged {_cell(first) or '-'} to {_cell(last) or '-'}. Index = {index_name}. "
         "Prices are the close of the signal bar (you act at the next open, so real fills differ a little)."],
        [],
    ]
    summary = _table(SUMMARY, pd.DataFrame(rows), {
        "strategy": "Strategy", "open": "Open positions", "open_avg": "Open: avg return",
        "open_vs": "Open: avg vs index", "closed": "Closed trades", "win_rate": "Closed: win rate",
        "closed_avg": "Closed: avg return", "closed_vs": "Closed: avg vs index", "avg_days": "Closed: avg days held",
        "buys": "BUY signals", "skipped": "Skipped (no slot)", "filtered": "Blocked by filters",
        "first": "First signal"},
        pct=["open_avg", "open_vs", "win_rate", "closed_avg", "closed_vs"], preamble=preamble)

    # ---- Open positions
    o = opened.sort_values(["strategy", "return"], ascending=[True, False]) if not opened.empty else opened
    open_tab = _table(OPEN, o, {
        "strategy": "Strategy", "ticker": "Ticker", "origin": "Origin", "entry_date": "Signal date",
        "entry_price": "Signal price", "exit_price": "Last price", "exit_date": "Last date", "return": "Return", "index_return": "Index return",
        "vs_index": "vs index", "days_held": "Days held", "sell_below": "Sells if close below",
        "distance": "Distance to exit", "exit_rule": "Exit rule", "trend_gap": "Trend gap (fast vs slow avg)",
        **FUND_COLUMNS, **DIV_COLUMNS},
        pct=["return", "index_return", "vs_index", "distance", "trend_gap", "div_yield", "gross_yield"],
        price=["entry_price", "exit_price", "sell_below"],
        empty_note="No open paper positions yet.")

    # ---- Closed trades
    c = closed.sort_values("exit_date", ascending=False) if not closed.empty else closed
    closed_tab = _table(CLOSED, c, {
        "strategy": "Strategy", "ticker": "Ticker", "origin": "Origin", "entry_date": "Signal date",
        "entry_price": "Signal price", "exit_date": "Exit date", "exit_price": "Exit price", "return": "Return", "index_return": "Index return",
        "vs_index": "vs index", "days_held": "Days held", "exit_reason": "Exit reason"},
        pct=["return", "index_return", "vs_index"], price=["entry_price", "exit_price"],
        empty_note="No closed trades yet.")

    # ---- Signals
    sig = log.sort_values(["bar_date", "logged_at"], ascending=False, kind="stable") if not log.empty else log
    signals_tab = _table(SIGNALS, sig, {
        "bar_date": "Bar date", "strategy": "Strategy", "ticker": "Ticker", "action": "Action",
        "price": "Signal price", "reason": "Reason", "logged_at": "Logged (UTC)"},
        price=["price"], empty_note="No signals logged yet.")

    return [summary, open_tab, closed_tab, signals_tab]


def radar_tab(rows: list, preamble: list[str], dividends: dict | None = None, fund: dict | None = None) -> Tab:
    """rows = radar.RadarRow list (closest to triggering first); preamble = title / market lines."""
    df = pd.DataFrame([r.row() for r in rows]) if rows else pd.DataFrame()
    if not df.empty:
        df = _div_cols(df, dividends)
        df = _fund_cols(df, fund)
        df["note"] = ["turned up today - market filter blocked the BUY" if tr
                      else "already above 20-day avg: needs a dip, then a reclaim" if ab else ""
                      for tr, ab in zip(df["triggered"], df["above_fast"])]
    return _table(RADAR, df, {
        "ticker": "Ticker", "close": "Close", "trigger": "Trigger: close above", "gap": "Gap to trigger",
        "vs_slow": "vs 200-day avg", "off_high": "vs 1-year high", "low_vs_slow": "Deepest vs 200-day",
        "days_left": "Days left in setup", "note": "Note", "turnover": "Turnover $/day", **FUND_COLUMNS,
        **DIV_COLUMNS},
        pct=["gap", "vs_slow", "off_high", "low_vs_slow", "div_yield", "gross_yield"], price=["close", "trigger"],
        preamble=[[x] for x in preamble] + [[]], empty_note="Nothing set up right now.")


# ---------------------------------------------------------------- writing

def sheet_id_from(value: str) -> str:
    """Accept a bare id or a full https://docs.google.com/spreadsheets/d/<id>/edit URL."""
    m = re.search(r"/d/([A-Za-z0-9_-]+)", value or "")
    return m.group(1) if m else (value or "").strip()


def _col(n: int) -> str:
    """0-based column index -> A1 letters."""
    s = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def formats_for(tab: Tab) -> list[dict]:
    last_col = _col(tab.n_cols - 1)
    h = tab.header_row + 1                      # 1-based sheet row of the header
    end = max(len(tab.rows), h + 1)
    out = [{"range": f"A{h}:{last_col}{h}",
            "format": {"textFormat": {"bold": True}, "backgroundColor": {"red": 0.9, "green": 0.92, "blue": 0.95}}}]
    if tab.header_row > 0:
        out.append({"range": "A1", "format": {"textFormat": {"bold": True, "fontSize": 13}}})
    for cols, pattern, kind in ((tab.pct_cols, PCT, "PERCENT"), (tab.price_cols, PRICE, "NUMBER")):
        for c in cols:
            out.append({"range": f"{_col(c)}{h + 1}:{_col(c)}{end}",
                        "format": {"numberFormat": {"type": kind, "pattern": pattern}}})
    return out


def write_tabs(tabs: list[Tab], sheet_id: str, credentials: dict | str, client=None) -> str:
    """Write the tabs into the spreadsheet; returns its URL. `client` is for tests."""
    if client is None:
        import gspread
        info = json.loads(credentials) if isinstance(credentials, str) else credentials
        client = gspread.service_account_from_dict(info)
    sh = client.open_by_key(sheet_id_from(sheet_id))
    existing = {ws.title: ws for ws in sh.worksheets()}
    for tab in tabs:
        n_rows, n_cols = max(len(tab.rows), tab.header_row + 2), max(tab.n_cols, 2)
        ws = existing.get(tab.name)
        if ws is None:
            ws = sh.add_worksheet(title=tab.name, rows=n_rows, cols=n_cols)
        else:
            ws.clear()
            ws.resize(rows=n_rows, cols=n_cols)
        width = tab.n_cols
        values = [list(r) + [""] * (width - len(r)) for r in tab.rows]
        ws.update(values=values, range_name="A1", value_input_option="USER_ENTERED")
        ws.batch_format(formats_for(tab))
        ws.freeze(rows=tab.header_row + 1)
        existing[tab.name] = ws
    # tidy a brand-new spreadsheet: drop the blank default tab and put ours first
    for blank in ("Sheet1", "Sheet 1"):
        ws = existing.get(blank)
        if ws is not None and not any(any(c for c in r) for r in ws.get_all_values()):
            sh.del_worksheet(ws)
            existing.pop(blank)
    try:
        ours = [existing[n] for n in TAB_ORDER if n in existing]
        others = [ws for t, ws in existing.items() if t not in TAB_ORDER]
        sh.reorder_worksheets(ours + others)
    except Exception:  # ordering is cosmetic
        pass
    return getattr(sh, "url", "")


def explain_error(exc: Exception, credentials: dict | str | None) -> str:
    """Turn the common Google errors into a next step."""
    try:
        info = json.loads(credentials) if isinstance(credentials, str) else (credentials or {})
        email = info.get("client_email", "the service account email")
    except Exception:
        email = "the service account email"
    msg = f"{type(exc).__name__}: {exc}"
    if "SpreadsheetNotFound" in msg or "404" in msg or "not found" in msg.lower():
        return (msg + f"\n-> Check GOOGLE_SHEET_ID, and that the sheet is shared with {email} as Editor.")
    if "has not been used" in msg or "is disabled" in msg or "SERVICE_DISABLED" in msg:
        return msg + "\n-> Enable the Google Sheets API in the same Google Cloud project as the service account."
    if "403" in msg or "PERMISSION_DENIED" in msg:
        return msg + f"\n-> Share the sheet with {email} as Editor (Viewer is not enough)."
    if "JSONDecodeError" in msg or "Expecting" in msg:
        return msg + "\n-> GOOGLE_SERVICE_ACCOUNT_JSON should be the whole contents of the downloaded key file."
    return msg
