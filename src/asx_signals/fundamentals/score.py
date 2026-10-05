"""A fundamentals score per stock, point-in-time, from the broker exports.

Four subscores, each 0-100 = the stock's percentile among all scored stocks on that date
(50 = middle of the pack), then averaged into a total:

  quality   ROE, cash conversion (operating cash flow / profit), plus for industrials ROIC and EBIT
            margin; banks cost-to-income (lower = better); insurers combined ratio (lower = better)
  growth    EPS growth over 3 years and 1 year, and the latest half-year EPS vs the same half a year
            earlier; plus revenue / net interest income / earned premium growth over 3 years
  safety    industrials: net gearing (lower = better), interest cover, current ratio;
            banks and insurers: equity / total assets
  value     earnings yield (EPS over the last 12 months / today's price), book value / price,
            and for industrials gross cash flow per share / price

Plus a Piotroski F-score (0-9, industrials only): nine pass/fail tests of this year vs last year -
profitable, cash positive, ROA up, cash flow above profit, less long-term debt, better current
ratio, no new shares, better margin, better asset turnover.

Point-in-time: a result counts only from its "known by" date (the results announcement, else period
end + 2 months), and the price is the close on the scoring date. Industry-specific measures are only
ranked within the same layout (industrial / bank / insurer) when it has at least MIN_PEERS stocks;
otherwise comparable measures (ROE, EPS growth, earnings yield) are ranked against everyone and the
industry-specific ones are left out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .parse import known_by_dates

MIN_PEERS = 5
STALE_DAYS = 395                 # latest annual result known > 13 months ago -> a newer one is overdue

PL, BS, CF, RA, GR, PS, SA = ("Profit Loss", "Balance Sheet", "Cash Flow", "Ratio Analysis", "Growth Rates",
                              "Per Share Statisticts", "Sundry Analysis")

# metric -> (subscore, direction: +1 higher is better / -1 lower is better, layouts it applies to,
#            compare across layouts when a layout has too few peers)
ALL = {"industrial", "bank", "insurer"}
METRICS = {
    "roe": ("quality", 1, ALL, True),
    "cash_conv": ("quality", 1, {"industrial"}, False),
    "roic": ("quality", 1, {"industrial"}, False),
    "ebit_margin": ("quality", 1, {"industrial"}, False),
    "cost_income": ("quality", -1, {"bank"}, False),
    "combined_ratio": ("quality", -1, {"insurer"}, False),
    "eps_g3": ("growth", 1, ALL, True),
    "eps_g1": ("growth", 1, ALL, True),
    "hy_eps_g": ("growth", 1, ALL, True),
    "rev_g3": ("growth", 1, ALL, True),
    "net_gearing": ("safety", -1, {"industrial"}, False),
    "int_cover": ("safety", 1, {"industrial"}, False),
    "current_ratio": ("safety", 1, {"industrial"}, False),
    "equity_assets": ("safety", 1, {"bank", "insurer"}, False),
    "earn_yield": ("value", 1, ALL, True),
    "book_yield": ("value", 1, ALL, False),       # banks always look cheap on book: same layout only
    "cf_yield": ("value", 1, {"industrial"}, False),
}
SUBSCORES = ["quality", "growth", "safety", "value"]


def wide(fin: pd.DataFrame, ann: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (ticker, period_type, period_end) with 'Sheet|Item' columns and known_by."""
    if fin.empty:
        return pd.DataFrame()
    f = fin.assign(key=fin["sheet"] + "|" + fin["item"])
    w = f.pivot_table(index=["ticker", "layout", "period_type", "period_end"], columns="key", values="value",
                      aggfunc="last").reset_index()
    kb = known_by_dates(fin, ann if ann is not None else pd.DataFrame())
    return w.merge(kb, on=["ticker", "period_end", "period_type"], how="left")


def _g(row, *keys):
    for k in keys:
        if k in row.index:
            v = row[k]
            if v is not None and v == v:
                return float(v)
    return np.nan


def _div(a, b):
    return a / b if a == a and b == b and b != 0 else np.nan


def _growth(new, old):
    return (new - old) / abs(old) if new == new and old == old and old != 0 else np.nan


def _fscore(cur, prev) -> float:
    """Piotroski F-score from two consecutive annual rows (industrials)."""
    if prev is None:
        return np.nan
    def vals(r):
        ta = _g(r, f"{BS}|Total Assets")
        return dict(
            ni=_g(r, f"{PL}|Net Profit after Tax Before Abnormals", f"{PL}|Reported NPAT After Abnormals"),
            cfo=_g(r, f"{CF}|Net Operating Cashflows"), ta=ta,
            ltd=_g(r, f"{BS}|NCL - Long-Term Debt"),
            cr=_div(_g(r, f"{BS}|Total Current Assets"), _g(r, f"{BS}|Total Curr. Liabilities")),
            sh=_g(r, f"{PS}|Shares Outstand. (EOP)", f"{PL}|Shares Outstanding at Period End"),
            rev=_g(r, f"{PL}|Operating Revenue"), ebit=_g(r, f"{PL}|EBIT"))
    c, p = vals(cur), vals(prev)
    if not (c["ta"] == c["ta"] and p["ta"] == p["ta"] and c["ni"] == c["ni"]):
        return np.nan
    roa_c, roa_p = _div(c["ni"], c["ta"]), _div(p["ni"], p["ta"])
    lev_c, lev_p = _div(c["ltd"] if c["ltd"] == c["ltd"] else 0, c["ta"]), _div(p["ltd"] if p["ltd"] == p["ltd"] else 0, p["ta"])
    tests = [roa_c > 0, c["cfo"] > 0, roa_c > roa_p, c["cfo"] > c["ni"], lev_c <= lev_p,
             c["cr"] > p["cr"], not (c["sh"] > p["sh"] * 1.02),
             _div(c["ebit"], c["rev"]) > _div(p["ebit"], p["rev"]),
             _div(c["rev"], c["ta"]) > _div(p["rev"], p["ta"])]
    return float(sum(bool(t) for t in tests))


def metrics_at(w: pd.DataFrame, as_of: pd.Timestamp, prices: dict[str, float] | None = None) -> pd.DataFrame:
    """Raw metrics per ticker using only results known by `as_of` and the price on that date."""
    as_of = pd.Timestamp(as_of)
    known = w[w["known_by"] <= as_of]
    rows = []
    for t, g in known.groupby("ticker"):
        fy = g[g["period_type"] == "FY"].sort_values("period_end")
        hy = g[g["period_type"] == "HY"].sort_values("period_end")
        if fy.empty:
            continue
        cur = fy.iloc[-1]
        prev = fy.iloc[-2] if len(fy) > 1 and (cur["period_end"] - fy.iloc[-2]["period_end"]).days < 400 else None
        layout = cur["layout"]
        price = (prices or {}).get(t, np.nan)

        eps = _g(cur, f"{PL}|EPS Adjusted (cents/share)")
        ttm, hy_g = eps, np.nan
        if len(hy):
            h = hy.iloc[-1]
            h_prev = hy[(hy["period_end"] < h["period_end"] - pd.Timedelta(days=300))
                        & (hy["period_end"] > h["period_end"] - pd.Timedelta(days=430))]
            if len(h_prev):
                he, hp = _g(h, f"{PL}|EPS Adjusted (cents/share)"), _g(h_prev.iloc[-1], f"{PL}|EPS Adjusted (cents/share)")
                hy_g = _growth(he, hp)
                if h["period_end"] > cur["period_end"] and he == he and hp == hp:
                    ttm = eps + he - hp            # latest 12 months: last year + new half - old half
        npat = _g(cur, f"{PL}|Net Profit after Tax Before Abnormals", f"{PL}|Reported NPAT After Abnormals")
        cfo = _g(cur, f"{CF}|Net Operating Cashflows")
        ta, te = _g(cur, f"{BS}|Total Assets"), _g(cur, f"{BS}|Total Equity")
        bvps = _g(cur, f"{RA}|BV per Share ($)", f"{RA}|BV Per Share ($)")
        if price != price:                      # no live price: use the result date's own ratios
            per = _g(cur, f"{RA}|PER")
            ey = 1 / per if per == per and per > 0 else np.nan
            pbv = _g(cur, f"{RA}|Price/Book Value", f"{RA}|Price/BV", f"{RA}|Price to BV")
            by = 1 / pbv if pbv == pbv and pbv > 0 else np.nan
            cfy = np.nan
        else:
            ey = _div(ttm / 100, price)
            by = _div(bvps, price)
            cfy = _div(_g(cur, f"{RA}|Gross CF per Share ($)"), price)
        rec = {
            "ticker": t, "layout": layout, "fy_end": cur["period_end"], "known_by": cur["known_by"],
            "hy_end": hy.iloc[-1]["period_end"] if len(hy) else pd.NaT, "price": price,
            "roe": _g(cur, f"{RA}|ROE (%)"),
            "cash_conv": _div(cfo, npat) if npat == npat and npat > 0 else np.nan,
            "roic": _g(cur, f"{RA}|ROIC (%)"), "ebit_margin": _g(cur, f"{RA}|EBIT Margin (%)"),
            "cost_income": _g(cur, f"{RA}|Cost-to-Income (%)"),
            "combined_ratio": _g(cur, f"{RA}|Combined Ratio (%)"),
            "eps_g3": _g(cur, f"{GR}|EPS Adj 3 Year (%)", f"{GR}|Adjusted EPS 3 Year (%)"),
            "eps_g1": _g(cur, f"{GR}|EPS Adj 1 Year (%)", f"{GR}|Adjusted EPS 1 Year (%)"),
            "hy_eps_g": hy_g * 100 if hy_g == hy_g else np.nan,
            "rev_g3": _g(cur, f"{GR}|Operating Rev. 3 Year (%)", f"{GR}|Net Interest Inc 3 Year (%)",
                         f"{GR}|Net Earn Premium 3 Year (%)"),
            "net_gearing": _g(cur, f"{RA}|Net Gearing (%)"),
            "int_cover": _g(cur, f"{RA}|Net Interest Cover"),
            "current_ratio": _g(cur, f"{RA}|Current Ratio"),
            "equity_assets": _div(te, ta) * 100 if te == te else np.nan,
            "earn_yield": ey * 100 if ey == ey else np.nan, "book_yield": by * 100 if by == by else np.nan,
            "cf_yield": cfy * 100 if cfy == cfy else np.nan,
            "pe": _div(price, ttm / 100) if price == price and ttm == ttm and ttm > 0 else np.nan,
            "fscore": _fscore(cur, prev) if layout == "industrial" else np.nan,
            "stale": (as_of - cur["known_by"]).days > STALE_DAYS,
        }
        if layout == "industrial" and rec["net_gearing"] == rec["net_gearing"] and rec["net_gearing"] < 0 \
                and rec["int_cover"] != rec["int_cover"]:
            rec["int_cover"] = 999.0           # net cash and no interest bill: as safe as it gets
        rows.append(rec)
    return pd.DataFrame(rows)


def score(m: pd.DataFrame) -> pd.DataFrame:
    """Percentile-rank the metrics (one date's cross-section) into the four subscores and a total."""
    if m.empty:
        return m
    out = m.copy()
    pct_cols = {}
    for name, (sub, sign, layouts, fallback) in METRICS.items():
        col = (m[name].astype(float) * sign).where(m["layout"].isin(layouts))
        r = pd.Series(np.nan, index=m.index)
        pooled = col.notna() & False
        for lay in layouts:
            mask = (m["layout"] == lay) & col.notna()
            if mask.sum() >= MIN_PEERS:
                r[mask] = col[mask].rank(pct=True)
            elif fallback:
                pooled |= mask
        if pooled.any():                        # too few peers: rank against every stock instead
            everyone = col.rank(pct=True)
            r[pooled] = everyone[pooled]
        pct_cols[name] = r * 100
    pct = pd.DataFrame(pct_cols)
    for sub in SUBSCORES:
        cols = [k for k, v in METRICS.items() if v[0] == sub]
        out[sub] = pct[cols].mean(axis=1, skipna=True)
    out["total"] = out[SUBSCORES].mean(axis=1, skipna=True)
    return out


def current_scores(w: pd.DataFrame, prices: dict[str, float], as_of: pd.Timestamp) -> pd.DataFrame:
    return score(metrics_at(w, as_of, prices)).sort_values("total", ascending=False).reset_index(drop=True)


def history(w: pd.DataFrame, closes: pd.DataFrame, start="2010-01-01", end=None) -> pd.DataFrame:
    """Month-end scores, point-in-time. `closes` = DataFrame of daily closes (columns = tickers)."""
    end = pd.Timestamp(end or closes.index.max())
    dates = pd.date_range(start, end, freq="ME")
    out = []
    c = closes.sort_index().ffill()
    for d in dates:
        px = c[c.index <= d]
        prices = px.iloc[-1].dropna().to_dict() if len(px) else {}
        s = score(metrics_at(w, d, prices))
        if len(s):
            s.insert(0, "date", d)
            out.append(s[["date", "ticker", "layout"] + SUBSCORES + ["total", "fscore", "stale"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def reasons(r) -> str:
    """Short plain-English summary of the headline figures for one scored row."""
    def pct(v):
        return ">+200%" if v > 200 else ("<-100%" if v < -100 else f"{v:+.0f}%")
    bits = []
    if r["roe"] == r["roe"]:
        bits.append(f"ROE {r['roe']:.0f}%")
    if r["eps_g3"] == r["eps_g3"]:
        bits.append(f"EPS {pct(r['eps_g3'])}/yr (3y)")
    if r["hy_eps_g"] == r["hy_eps_g"]:
        bits.append(f"last half EPS {pct(r['hy_eps_g'])}")
    if r["layout"] == "industrial" and r["net_gearing"] == r["net_gearing"]:
        bits.append("net cash" if r["net_gearing"] < 0 else f"net gearing {r['net_gearing']:.0f}%")
    if r["layout"] != "industrial" and r["equity_assets"] == r["equity_assets"]:
        bits.append(f"equity/assets {r['equity_assets']:.0f}%")
    if r["pe"] == r["pe"]:
        bits.append(f"P/E {r['pe']:.0f}")
    elif r["earn_yield"] == r["earn_yield"] and r["earn_yield"] <= 0:
        bits.append("loss-making")
    return ", ".join(bits)


SCORE_COLUMNS = {"ticker": "Ticker", "held": "Held / signal", "layout": "Layout", "total": "Score",
                 "quality": "Quality", "growth": "Growth", "safety": "Safety", "value": "Value",
                 "fscore": "F-score (0-9)", "based_on": "Based on", "why": "Headline figures", "flag": "Note"}


def score_tab(s: pd.DataFrame, updated: str, held: dict[str, str] | None = None):
    from ..live.sheets import _table

    d = s.copy()
    d["held"] = d["ticker"].map(held or {}).fillna("")
    d["based_on"] = [f"FY {r.fy_end:%m/%Y}" + (f", HY {r.hy_end:%m/%Y}" if pd.notna(r.hy_end) and r.hy_end > r.fy_end else "")
                     for r in d.itertuples()]
    d["why"] = [reasons(r) for _, r in d.iterrows()]
    d["flag"] = ["results overdue - update the download" if st else ("price from result date" if p != p else "")
                 for st, p in zip(d["stale"], d["price"])]
    for c in SUBSCORES + ["total"]:
        d[c] = d[c].round(0)
    pre = [["Fundamental scores"], [f"Updated {updated}"],
           ["Each score is a percentile 0-100 against the other stocks with files (50 = middle). Score = average of "
            "quality, growth, safety and value. F-score = Piotroski's 9 health checks (industrials only)."]]
    return _table("Fundamental scores", d, SCORE_COLUMNS, preamble=pre, empty_note="no stocks with annual results")
