"""What we have per stock, how current it is, and anything that looks wrong.

Only metadata goes into the report (periods, flags, which line looks odd) - never the Bloomberg
figures themselves, because GitHub run logs of a public repo are visible to anyone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .parse import ParsedFolder, known_by_dates

KEY_ITEMS = {        # lines that normally move slowly, so a units slip stands out (profit can swing for real)
    "industrial": ["Operating Revenue", "Total Assets"],
    "bank": ["Net Interest Income", "Total Assets"],
    "insurer": ["Net Earned Premium", "Total Assets"],
}
STALE_MONTHS = {"FY": 14, "HY": 14}    # each comes once a year: the next one is due 12 months + 2 to report


def sanity_issues(fin: pd.DataFrame, jump: float = 5.0) -> list[dict]:
    """Flag a value that is more than `jump` x BOTH neighbouring periods (or under 1/jump of both)
    while those neighbours agree with each other: the classic units error (QBE Dec 2017 looks 10x)."""
    issues = []
    if fin.empty:
        return issues
    for (t, pt, layout), g in fin.groupby(["ticker", "period_type", "layout"]):
        for item in KEY_ITEMS.get(layout, []):
            s = g[g["item"] == item].sort_values("period_end").drop_duplicates("period_end")
            v = s["value"].abs().to_numpy()
            for i in range(1, len(v) - 1):
                a, b, c = v[i - 1], v[i], v[i + 1]
                steady = max(a, c) <= 2 * min(a, c)          # the neighbours agree with each other
                if min(a, b, c) > 0 and steady and ((b > jump * a and b > jump * c) or (b * jump < a and b * jump < c)):
                    ratio = b / np.sqrt(a * c)
                    size = f"{ratio:.0f}x" if ratio >= 1 else f"1/{1 / ratio:.0f} of"
                    issues.append({"ticker": t, "period_type": pt, "period_end": s["period_end"].iloc[i],
                                   "issue": f"{item} looks {size} its neighbouring periods - units error?"})
    return issues


def coverage(parsed: ParsedFolder, watchlist: list[str], today: pd.Timestamp | None = None) -> pd.DataFrame:
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    fin, dv, an = parsed.financials, parsed.dividends, parsed.announcements
    kb = known_by_dates(fin, an)
    issues = pd.DataFrame(sanity_issues(fin))
    rows = []
    tickers = list(dict.fromkeys(list(watchlist) + (sorted(fin["ticker"].dropna().unique()) if not fin.empty else [])))
    for t in tickers:
        f = fin[fin["ticker"] == t] if not fin.empty else fin
        r = {"ticker": t, "in_watchlist": "yes" if t in watchlist else "NO", "layout": "", "fy_latest": None,
             "fy_periods": 0, "hy_latest": None, "hy_periods": 0, "dividend_file": "", "announcements": "",
             "known_by": "", "status": "", "issues": ""}
        if f.empty:
            r["status"] = "no financial file yet"
            rows.append(r)
            continue
        r["layout"] = f["layout"].iloc[0]
        notes = []
        for pt in ("FY", "HY"):
            p = f[f["period_type"] == pt]["period_end"]
            if len(p):
                r[f"{pt.lower()}_latest"] = p.max()
                r[f"{pt.lower()}_periods"] = p.nunique()
                if p.max() < today - pd.DateOffset(months=STALE_MONTHS[pt]):
                    notes.append(f"{pt} stale (latest {p.max():%m/%Y})")
            else:
                notes.append(f"no {'annual' if pt == 'FY' else 'half-year'} file")
        # dividends: file present? else check the financials' DPS line to confirm 'pays nil'
        d = dv[dv["ticker"] == t] if not dv.empty else dv
        if len(d):
            r["dividend_file"] = f"yes, {len(d)} dividends, last ex {d['ex_date'].max():%m/%Y}"
        else:
            dps = f[f["item"].str.startswith(("DPS", "Total Div"), na=False)]["value"]
            paid = (dps.fillna(0) > 0).any()
            r["dividend_file"] = "MISSING (financials show dividends)" if paid else "none (pays nil)"
            if paid:
                notes.append("dividend file missing")
        a = an[an["ticker"] == t] if not an.empty else an
        r["announcements"] = f"{len(a)} ({a['date'].min():%m/%Y}-{a['date'].max():%m/%Y})" if len(a) else ""
        k = kb[kb["ticker"] == t]
        if len(k):
            n_act = (k["known_by_source"] == "announcement").sum()
            r["known_by"] = f"{n_act} actual / {len(k) - n_act} estimated"
        if not issues.empty:
            it = issues[issues["ticker"] == t]
            r["issues"] = "; ".join(f"{x.period_type} {x.period_end:%m/%Y}: {x.issue}" for x in it.itertuples())
        r["status"] = "; ".join(notes) or "ok"
        rows.append(r)
    return pd.DataFrame(rows)


COLUMNS = {"ticker": "Ticker", "in_watchlist": "In watchlist", "layout": "Layout", "fy_latest": "Latest annual",
           "fy_periods": "Annual periods", "hy_latest": "Latest half-year", "hy_periods": "Half-year periods",
           "dividend_file": "Dividends", "announcements": "Announcements", "known_by": "Results dates",
           "status": "Status", "issues": "Looks wrong"}


def _mmyy(v) -> str:
    return "" if v is None or pd.isna(v) else f"{pd.Timestamp(v):%m/%Y}"


def report_text(cov: pd.DataFrame, files: list[dict], skipped: list[dict] | None = None) -> str:
    """Plain-text report (metadata only - safe for a public run log)."""
    have = cov[cov["status"] != "no financial file yet"]
    missing = cov[(cov["status"] == "no financial file yet") & (cov["in_watchlist"] == "yes")]
    kinds = pd.Series([f["kind"] for f in files]).value_counts().to_dict() if files else {}
    lines = [f"Fundamentals import: {len(files)} file(s) read - "
             + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())),
             f"Stocks with financials: {len(have)}  |  watchlist stocks with no file yet: {len(missing)}", ""]
    if len(have):
        lines.append(f"{'Ticker':<8} {'WL':<3} {'Layout':<10} {'Annual':<12} {'Half-year':<12} {'Dividends':<36} Status")
        for r in have.itertuples(index=False):
            fy = f"{_mmyy(r.fy_latest)} ({r.fy_periods})" if r.fy_periods else "-"
            hy = f"{_mmyy(r.hy_latest)} ({r.hy_periods})" if r.hy_periods else "-"
            lines.append(f"{r.ticker:<8} {r.in_watchlist[:3]:<3} {r.layout:<10} {fy:<12} {hy:<12} "
                         f"{r.dividend_file[:36]:<36} {r.status}")
            if r.issues:
                lines.append(f"{'':<8} ! {r.issues}")
        lines.append("")
    attention = [f for f in files if f["kind"] in ("unknown", "error") or "rename" in f["note"]
                 or "not recognised" in f["note"] or f["note"] == "no data rows"]
    if attention or skipped:
        lines.append("Files needing attention:")
        lines += [f"  {f['file']}: {f['note']}" for f in attention]
        lines += [f"  {s['path']}: skipped - {s['reason']}" for s in (skipped or [])]
        lines.append("")
    lines.append("File names: dividend and announcement exports need the stock code first, "
                 "e.g. WTC_dividends.xls, WTC_announcements.xlsx (financial downloads can have any name).")
    return "\n".join(lines)


def coverage_tabs(cov: pd.DataFrame, files: list[dict], skipped: list[dict], updated: str):
    """Two Sheet tabs: 'Fundamentals' (one row per stock, stocks with files first) and 'Fundamentals files'."""
    from ..live.sheets import Tab, _table

    c = cov.copy()
    c["_order"] = (c["status"] == "no financial file yet").astype(int)
    c = c.sort_values(["_order", "ticker"]).drop(columns="_order")
    for col in ("fy_latest", "hy_latest"):
        c[col] = c[col].map(_mmyy)
    n_have = int((cov["status"] != "no financial file yet").sum())
    pre = [["Fundamentals coverage"], [f"Updated {updated}"],
           [f"{n_have} stock(s) with financial files, {len(cov) - n_have} without. Status 'ok' = current annual "
            "and half-year results, dividend file present (or the company pays nil)."]]
    stocks = _table("Fundamentals", c, COLUMNS, preamble=pre)
    f = pd.DataFrame(files or [], columns=["file", "kind", "ticker", "note"])
    s = pd.DataFrame([{"file": x["path"], "kind": "skipped", "ticker": "", "note": x["reason"]} for x in skipped or []],
                     columns=["file", "kind", "ticker", "note"])
    ftab = _table("Fundamentals files", pd.concat([f, s], ignore_index=True),
                  {"file": "File", "kind": "Recognised as", "ticker": "Stock", "note": "Notes"},
                  preamble=[["Files read from the Drive folder"], [f"Updated {updated}"]],
                  empty_note="no files found")
    return [stocks, ftab]


DETAIL_ITEMS = {
    "industrial": ["Operating Revenue", "EBITDA", "EBIT", "Net Profit after Tax Before Abnormals",
                   "Reported NPAT After Abnormals", "EPS Adjusted (cents/share)", "Total Div - Ex. Special",
                   "Total Franking - Ex. Spec", "Payout Ratio Ex. Special (%)", "EBIT Margin (%)", "ROE (%)",
                   "ROIC (%)", "Net Gearing (%)", "Net Interest Cover", "Current Ratio", "Net Operating Cashflows",
                   "Free Cash Flow", "Capex", "Net Debt", "BV per Share ($)", "NTA per Share ($)",
                   "Shares Outstand. (EOP)", "PER", "EV/EBITDA", "Operating Rev. 3 Year (%)", "EPS Adj 3 Year (%)",
                   "EPS Adj 1 Year (%)"],
    "bank": ["Net Interest Income", "Non Interest Income", "Prov. For Doubtful Debts", "Non Interest Expense",
             "Net Profit after Tax Before Abnormals", "EPS Adjusted (cents/share)", "Total Div - Ex. Special",
             "Net Interest Margin (%)", "Cost-to-Income (%)", "ROE (%)", "Total Equity", "Total Assets",
             "BV Per Share ($)", "PER", "Adjusted EPS 3 Year (%)"],
    "insurer": ["Net Earned Premium", "Underwriting Profit", "Investment Income",
                "Net Profit after Tax Before Abnormals", "EPS Adjusted (cents/share)", "Total Div - Ex. Special",
                "ROE (%)", "Combined Ratio (%)", "Net Gearing (%)", "BV per Share ($)", "Net Operating Cashflows",
                "Shares Outstand. (EOP)", "PER", "Adjusted EPS 3 Year (%)"],
}


def _fmt(v) -> str:
    if v != v:
        return "-"
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.2f}bn"
    if a >= 1e6:
        return f"{v / 1e6:.1f}m"
    if a >= 1e4:
        return f"{v / 1e3:.0f}k"
    return f"{v:.2f}"


def detail_text(fin: pd.DataFrame, tickers: list[str], n: int = 6) -> str:
    """Key lines of the last n annual and half-year periods for each ticker (for a closer look)."""
    out = []
    for t in tickers:
        t = t.strip().upper()
        t = t if t.endswith(".AX") else t + ".AX"
        f = fin[fin["ticker"] == t] if not fin.empty else fin
        if f.empty:
            out.append(f"== {t}: no financial file\n")
            continue
        layout = f["layout"].iloc[0]
        items = DETAIL_ITEMS.get(layout, DETAIL_ITEMS["industrial"])
        out.append(f"== {t} ({layout})")
        for pt in ("FY", "HY"):
            g = f[(f["period_type"] == pt) & f["item"].isin(items)]
            if g.empty:
                continue
            w = g.pivot_table(index="item", columns="period_end", values="value", aggfunc="last")
            cols = sorted(w.columns)[-n:]
            w = w[cols].reindex([i for i in items if i in w.index])
            head = f"{'annual' if pt == 'FY' else 'half-year':<40}" + "".join(f"{c:%m/%y}".rjust(10) for c in cols)
            out.append(head)
            for item, row in w.iterrows():
                out.append(f"{item[:40]:<40}" + "".join(_fmt(v).rjust(10) for v in row))
            out.append("")
    return "\n".join(out)
