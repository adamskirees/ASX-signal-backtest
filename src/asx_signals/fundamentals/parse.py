"""Turn the broker exports into tidy tables.

Three kinds of file, recognised from their contents:

  financial download   sheets 'Profit Loss', 'Balance Sheet', 'Cash Flow', 'Per Share Statisticts',
                       'Growth Rates', 'Ratio Analysis', ... with columns ASX Code | Company Name |
                       Item | MM/YY ... . Annual vs half-year is read from the ratio sheet's share
                       price row ('Year End' / 'YE' = annual, 'Interim' / 'Period End' = half-year).
                       Layout: industrial, bank (Net Interest Income) or insurer (Net Earned Premium).
  dividend history     one sheet 'Dividend History' (no stock code inside: taken from the filename)
  announcements        date | time | pages | '!' = price sensitive | title (code from the filename)

Financials -> long table: ticker, period_end, period_type (FY/HY), layout, sheet, item, value, source.
When the same value appears in several downloads, the newest download wins (restatements).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .readers import read_workbook

FIN_SHEETS = {"Profit Loss", "Balance Sheet", "Cash Flow"}
GRID_HEADER = ["asx code", "company name", "item"]
RESULTS_RE = re.compile(r"(?:half[ -]?year|full[ -]?year|annual|preliminary final|appendix 4[de]|4[de] and|"
                        r"financial results|results (?:announcement|presentation)|investor report)", re.I)


@dataclass
class ParsedFolder:
    financials: pd.DataFrame
    dividends: pd.DataFrame
    announcements: pd.DataFrame
    files: list[dict] = field(default_factory=list)      # per file: name, kind, ticker, note


def _num(s: str) -> float:
    s = (s or "").strip().replace(",", "")
    if s in ("", "--", "-", "n/a", "N/A", "NA"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _period_end(label: str) -> pd.Timestamp | None:
    m = re.fullmatch(r"\s*(\d{1,2})/(\d{2}|\d{4})\s*", label or "")
    if not m:
        return None
    mon, yr = int(m.group(1)), int(m.group(2))
    if yr < 100:
        yr += 2000 if yr < 70 else 1900
    return pd.Timestamp(yr, mon, 1) + pd.offsets.MonthEnd(0)


def _date(s: str) -> pd.Timestamp | None:
    s = (s or "").strip()
    if not s or s == "--":
        return None
    for fmt in ("%d/%m/%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            continue
    return None


def ticker_from_name(name: str, known: set[str] | None = None) -> str | None:
    """'WTC_dividends.xls' -> 'WTC.AX'. Uses the first 2-5 letter/number token; with `known`
    (watchlist codes), only accepts codes in it."""
    for tok in re.split(r"[^A-Za-z0-9]+", Path(name).stem):
        t = tok.upper()
        if 2 <= len(t) <= 5 and t.isalnum() and not t.isdigit():
            code = f"{t}.AX"
            if known is None or code in known:
                return code
    return None


def classify(wb: dict) -> str:
    names = set(wb)
    if names & FIN_SHEETS and any(_is_grid(rows) for rows in wb.values()):
        return "financials"
    if any(n.strip().lower() == "dividend history" for n in names):
        return "dividends"
    rows = next(iter(wb.values()), [])
    if rows and len(rows[0]) >= 7 and _date(rows[0][1]) is not None:
        return "announcements"
    return "unknown"


def _is_grid(rows) -> bool:
    return bool(rows) and [c.strip().lower() for c in rows[0][:3]] == GRID_HEADER


def parse_financials(wb: dict, source: str) -> pd.DataFrame:
    ticker, ptype, layout = None, None, "industrial"
    items_pl = []
    for sheet, rows in wb.items():
        if _is_grid(rows) and len(rows) > 1 and rows[1]:
            ticker = ticker or (rows[1][0].strip().upper() + ".AX")
        if sheet == "Profit Loss":
            items_pl = [r[2] for r in rows[1:] if len(r) > 2]
        if sheet == "Ratio Analysis":
            for r in rows[1:]:
                item = r[2] if len(r) > 2 else ""
                if "share price" in item.lower():
                    low = item.lower()
                    ptype = "FY" if ("year end" in low or low.startswith("ye ")) else "HY"
    if any(i.startswith("Net Interest Income") for i in items_pl):
        layout = "bank"
    elif any(i.startswith("Net Earned Premium") for i in items_pl):
        layout = "insurer"
    out = []
    for sheet, rows in wb.items():
        if not _is_grid(rows):
            continue
        periods = [_period_end(h) for h in rows[0][3:]]
        for r in rows[1:]:
            if len(r) < 4 or not r[2]:
                continue
            for pe, v in zip(periods, r[3:]):
                if pe is None:
                    continue
                out.append((ticker, pe, ptype, layout, sheet, r[2].strip(), _num(v), source))
    return pd.DataFrame(out, columns=["ticker", "period_end", "period_type", "layout", "sheet", "item",
                                      "value", "source"])


def parse_dividends(wb: dict, ticker: str, source: str) -> pd.DataFrame:
    rows = next(v for k, v in wb.items() if k.strip().lower() == "dividend history")
    hdr = [h.strip().lower() for h in rows[0]]
    col = {h: i for i, h in enumerate(hdr)}
    get = lambda r, name: r[col[name]] if name in col and col[name] < len(r) else ""  # noqa: E731
    out = []
    for r in rows[1:]:
        ex = _date(get(r, "dividend ex date"))
        if ex is None:
            continue
        fr = _num(get(r, "franked %"))
        out.append({"ticker": ticker, "ex_date": ex, "pay_date": _date(get(r, "pay date")),
                    "balance_date": _date(get(r, "balance date")), "type": get(r, "dividend type"),
                    "cents": _num(get(r, "cent per share")), "currency": get(r, "currency"),
                    "franked": fr / 100 if fr == fr else np.nan, "note": get(r, "note"), "source": source})
    return pd.DataFrame(out)


def parse_announcements(wb: dict, ticker: str, source: str) -> pd.DataFrame:
    rows = next(iter(wb.values()))
    out = []
    for r in rows:
        if len(r) < 7:
            continue
        d = _date(r[1])
        if d is None:
            continue
        out.append({"ticker": ticker, "date": d, "time": r[2], "price_sensitive": r[4].strip() == "!",
                    "title": r[6].strip(), "source": source})
    return pd.DataFrame(out)


def parse_folder(paths: list[Path], known: set[str] | None = None,
                 modified: dict[str, str] | None = None) -> ParsedFolder:
    """`modified` = {path (or file name): ISO time} (from Drive) to pick the newest duplicate; else
    the download with the latest periods wins."""
    fins, divs, anns, files = [], [], [], []
    books = []
    for p in sorted(paths):
        try:
            wb = read_workbook(p)
            books.append((p, wb, classify(wb), None))
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the import
            books.append((p, None, "error", f"{type(exc).__name__}: {exc}"))
    # financial files first, so a dividend/announcement file can name a stock that has financials but
    # is not on the watchlist
    books.sort(key=lambda b: b[2] != "financials")
    known = set(known) if known is not None else None
    for p, wb, kind, err in books:
        rec = {"file": p.name, "kind": kind, "ticker": "", "note": err or ""}
        if err:
            files.append(rec)
            continue
        try:
            if kind == "financials":
                df = parse_financials(wb, p.name)
                if df.empty or df["ticker"].isna().all():
                    rec["note"] = "no data rows"
                else:
                    m = modified or {}
                    df["modified"] = m.get(str(p), m.get(p.name, ""))
                    df["path"] = str(p)
                    rec["ticker"] = df["ticker"].iloc[0]
                    if known is not None:
                        known.add(rec["ticker"])
                    rec["note"] = (f"{df['period_type'].iloc[0] or '?'} {df['layout'].iloc[0]}, "
                                   f"{df['period_end'].min():%m/%Y}-{df['period_end'].max():%m/%Y}")
                    if df["period_type"].isna().all():
                        rec["note"] += " (annual/half-year not recognised)"
                    fins.append(df)
            elif kind in ("dividends", "announcements"):
                t = ticker_from_name(p.name, known)
                if t is None:
                    eg = "WTC_dividends.xls" if kind == "dividends" else "WTC_announcements.xlsx"
                    rec["note"] = f"{kind} file, but no known stock code in the name - rename e.g. {eg}"
                else:
                    rec["ticker"] = t
                    df = (parse_dividends if kind == "dividends" else parse_announcements)(wb, t, p.name)
                    rec["note"] = f"{len(df)} rows"
                    (divs if kind == "dividends" else anns).append(df)
            else:
                rec["note"] = "not a recognised export"
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the import
            rec["kind"], rec["note"] = "error", f"{type(exc).__name__}: {exc}"
        files.append(rec)

    fin = pd.concat(fins, ignore_index=True) if fins else pd.DataFrame(
        columns=["ticker", "period_end", "period_type", "layout", "sheet", "item", "value", "source", "modified"])
    if not fin.empty:
        # the newest download wins for the same value (restatements): the file covering the latest
        # period, then the most recently modified one in Drive
        last = fin.groupby("path")["period_end"].max().rename("src_last")
        fin = fin.join(last, on="path").sort_values(["src_last", "modified"], kind="stable")
        fin = fin.drop_duplicates(["ticker", "period_end", "period_type", "sheet", "item"], keep="last")
        fin = fin.drop(columns=["src_last", "path"]).sort_values(["ticker", "period_type", "period_end", "sheet"])
    dv = pd.concat(divs, ignore_index=True).drop_duplicates(["ticker", "ex_date", "type", "cents"]) if divs else pd.DataFrame()
    an = pd.concat(anns, ignore_index=True).drop_duplicates(["ticker", "date", "time", "title"]) if anns else pd.DataFrame()
    return ParsedFolder(fin.reset_index(drop=True), dv, an, files)


def known_by_dates(fin: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    """Per (ticker, period_end, period_type): the date the result became public.
    Actual = the first price-sensitive results announcement within 100 days after the period end.
    Otherwise period end + 2 months (ASX deadline for half-year 4D and preliminary final 4E)."""
    if fin.empty:
        return pd.DataFrame(columns=["ticker", "period_end", "period_type", "known_by", "known_by_source"])
    keys = fin[["ticker", "period_end", "period_type"]].drop_duplicates()
    out = []
    for r in keys.itertuples(index=False):
        kb, src = r.period_end + pd.DateOffset(months=2), "estimated (+2 months)"
        if ann is not None and not ann.empty:
            a = ann[(ann["ticker"] == r.ticker) & ann["price_sensitive"]
                    & (ann["date"] > r.period_end) & (ann["date"] <= r.period_end + pd.Timedelta(days=100))
                    & ann["title"].str.contains(RESULTS_RE)]
            if len(a):
                kb, src = a["date"].min(), "announcement"
        out.append((r.ticker, r.period_end, r.period_type, kb, src))
    return pd.DataFrame(out, columns=["ticker", "period_end", "period_type", "known_by", "known_by_source"])
