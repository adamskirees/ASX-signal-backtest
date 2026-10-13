"""PEXA-type 'shock drop' study. Event day: close-to-close fall of at least X% on volume at least K x the
20-day median. Short from the next open (or 2 days later, after a confirmation day), 0.4% costs, borrow ignored.
Also the 'warning candles' before the drop (red rejection candle near a high)."""
import numpy as np, pandas as pd
from asx_signals import dividends as divs
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals.signals.filters import align_to
from asx_signals.signals.strategy import build_signals
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
S = load_settings(); st = DataStore("data"); as_of = default_as_of()
st.update(["PXA.AX"])
COST, SPLIT = 0.004, pd.Timestamp("2018-01-01")
bd = adjust(st.load(S.benchmark)); bc = bd["Close"]; bw = to_weekly(bd)["Close"]; b40 = moving_average(bw, 40, "sma")
idx_ok_w = (bw >= b40).astype(float)
pf = lambda r: r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() and (r > 0).any() else np.nan

# ---- PXA close-up
d0 = st.load("PXA.AX"); d = adjust(d0)
x = d[["Open", "High", "Low", "Close"]].copy(); x["Volume"] = d0["Volume"]
x["chg%"] = (x.Close.pct_change() * 100).round(1); x["gap%"] = ((x.Open / x.Close.shift(1) - 1) * 100).round(1)
x["vol_x"] = (x.Volume / x.Volume.rolling(20).median().shift(1)).round(1)
rng = (x.High - x.Low).replace(0, np.nan)
x["upper_wick"] = ((x.High - x[["Open", "Close"]].max(axis=1)) / rng).round(2)
x["close_pos"] = ((x.Close - x.Low) / rng).round(2)
x["e20"] = moving_average(x.Close, 20, "ema").round(2); x["e50"] = moving_average(x.Close, 50, "ema").round(2)
x["hi60"] = x.High.rolling(60).max().round(2)
print("PXA daily, 9 Mar - 17 Apr 2026"); print(x.loc["2026-03-09":"2026-04-17"].round(3).to_string())
print("\nPXA month-end:", ", ".join(f"{i:%b%y} {v:.2f}" for i, v in d.Close.resample("ME").last().loc["2025-09":].items()))
print("PXA big-volume days since Apr 2026:"); print(x.loc["2026-04-18":][x.loc["2026-04-18":].vol_x >= 3].round(3).to_string())
dv = divs.dividend_history(d0); print("PXA dividends:", dv[dv > 0].tail(5).to_dict())
bench = st.load(S.benchmark)
for name in ("daily_fast_wk_state", "weekly_long_state", "reversal_daily_selloff"):
    bars, sig = build_signals(d0, S.strategies[name], as_of, bench)
    s = sig.loc["2025-06":]; ev = s[s.long_entry.fillna(False) | s.long_exit.fillna(False)]
    print(f"PXA {name} entries/exits since Jun 2025:", [(str(i.date()), "BUY" if r.long_entry else "SELL") for i, r in ev.iterrows()])

# ---- event study
tick = sorted(set(load_watchlist()) | {"PXA.AX"})
rows, warn, base = [], [], []
H = (5, 20, 60, 120, 250)
for t in tick:
    d0 = st.load(t)
    if d0 is None or len(d0) < 400:
        continue
    d0 = d0[d0.index <= as_of]; d = adjust(d0)
    o, h, l, c = d.Open, d.High, d.Low, d.Close; v = d0.Volume
    n = len(c)
    r1 = c.pct_change(); vx = v / v.rolling(20).median().shift(1)
    e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema"); s200 = moving_average(c, 200, "sma")
    liq = (median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})) >= 500_000).shift(1, fill_value=False)
    pay = divs.dividend_history(d0).reindex(c.index).fillna(0).rolling("365D").sum() > 0
    iok = align_to(c.index, idx_ok_w).fillna(0).astype(bool)
    ib = bc.reindex(c.index).ffill()
    up_before = (c.shift(1) > s200.shift(1)) & (e20.shift(1) > e50.shift(1))
    near_hi = c.shift(1) >= 0.9 * h.rolling(250, min_periods=60).max().shift(1)
    C, O, E20, E50, IB = c.to_numpy(), o.to_numpy(), e20.to_numpy(), e50.to_numpy(), ib.to_numpy()
    last = -999
    cand = np.flatnonzero(((r1 <= -0.08) & (vx >= 3) & liq).to_numpy())
    for p in cand:
        if p - last < 60 or p + 3 >= n or c.index[p] < pd.Timestamp("2005-01-01"):
            continue
        last = p
        row = {"t": t, "date": c.index[p], "drop": r1.iloc[p], "volx": vx.iloc[p], "up_before": bool(up_before.iloc[p]),
               "near_hi": bool(near_hi.iloc[p]), "payer": bool(pay.iloc[p]), "idx_ok": bool(iok.iloc[p]),
               "day2": C[p + 1] / C[p] - 1}
        for lag in (1, 2):            # short at the next open, or the open after day 2 (after seeing day 2)
            e = O[p + lag]
            if not np.isfinite(e) or e <= 0:
                continue
            for hh in H:
                q = p + lag + hh
                if q < n:
                    row[f"r{lag}_{hh}"] = C[q] / e - 1
                    row[f"x{lag}_{hh}"] = C[q] / e - 1 - (IB[q] / IB[p + lag] - 1)
            # trades: (a) trailing - cover when the close is 15% / 25% above the lowest close since entry;
            #         (b) hold 60 days, 25% stop. Max 250 days.
            for k, trail in (("t15", 0.15), ("t25", 0.25)):
                xq, lo = None, e
                for q in range(p + lag, min(n, p + lag + 250)):
                    lo = min(lo, C[q])
                    if C[q] >= lo * (1 + trail):
                        xq = min(q + 1, n - 1); break
                xq = xq if xq is not None else min(n - 1, p + lag + 250)
                row[f"short{lag}_{k}"] = 1 - O[xq] / e - COST; row[f"days{lag}_{k}"] = xq - p - lag
            xq = None
            for q in range(p + lag, min(n, p + lag + 60)):
                if C[q] >= e * 1.25:
                    xq = min(q + 1, n - 1); break
            xq = xq if xq is not None else min(n - 1, p + lag + 60)
            row[f"short{lag}_h60"] = 1 - O[xq] / e - COST; row[f"days{lag}_h60"] = xq - p - lag
        rows.append(row)
    for p in range(250, n - 2, 20):   # baseline: any day, sampled every 20 days
        if not liq.iloc[p] or c.index[p] < pd.Timestamp("2005-01-01"):
            continue
        e = O[p + 1]; w = {"t": t, "date": c.index[p], "up_before": bool(up_before.iloc[p])}
        for hh in (5, 20, 60, 120):
            q = p + 1 + hh
            if q < n:
                w[f"r{hh}"] = C[q] / e - 1; w[f"x{hh}"] = w[f"r{hh}"] - (IB[q] / IB[p + 1] - 1)
                w[f"crash{hh}"] = (C[p + 1:q + 1].min() / e - 1) <= -0.15
        base.append(w)
    # warning candle: red day, upper wick >= half the range, closes in bottom third, within 3% of a 60-day high, vol >= 1.5x
    rng = (h - l).replace(0, np.nan)
    wick = (h - pd.concat([o, c], axis=1).max(axis=1)) / rng
    wc = (c < o) & (wick >= 0.5) & ((c - l) / rng <= 0.33) & (h >= 0.97 * h.rolling(60).max()) & (vx >= 1.5) & liq
    lastw = -999
    for p in np.flatnonzero(wc.to_numpy()):
        if p - lastw < 20 or p + 1 >= n or c.index[p] < pd.Timestamp("2005-01-01"):
            continue
        lastw = p; e = O[p + 1]
        w = {"t": t, "date": c.index[p], "up_before": bool(up_before.iloc[p])}
        for hh in (5, 20, 60, 120):
            q = p + 1 + hh
            if q < n:
                w[f"r{hh}"] = C[q] / e - 1; w[f"x{hh}"] = w[f"r{hh}"] - (IB[q] / IB[p + 1] - 1)
                w[f"crash{hh}"] = (C[p + 1:q + 1].min() / e - 1) <= -0.15
        warn.append(w)

D = pd.DataFrame(rows); W = pd.DataFrame(warn); B = pd.DataFrame(base)
print(f"\n\n######## SHOCK DROPS: fall >= 8% on >= 3x volume, liquid stocks, 2005+ (n={len(D)})")
def block(lab, m):
    for per, pm in (("train", D.date < SPLIT), ("test ", D.date >= SPLIT)):
        z = D[m & pm]
        if len(z) < 5:
            print(f"   {lab:<42} {per} n={len(z)}"); continue
        s = " | ".join(f"{hh}d med {z[f'r1_{hh}'].median():+5.1%} vs idx {z[f'x1_{hh}'].median():+5.1%} down {(z[f'r1_{hh}'] < 0).mean():.0%}"
                       for hh in (20, 60, 120, 250) if f"r1_{hh}" in z)
        print(f"   {lab:<42} {per} n={len(z):4d} | {s}")
        for lag in (1, 2):
            for k, lab2 in (("t15", "15% trailing"), ("t25", "25% trailing"), ("h60", "hold 60d, 25% stop")):
                rr = z[f"short{lag}_{k}"].dropna()
                print(f"   {'':<42}        short {'next open      ' if lag == 1 else 'after day 2    '} {lab2:<19}: "
                      f"win {(rr > 0).mean():.0%} avg {rr.mean():+.1%} med {rr.median():+.1%} pf {pf(rr):.2f} hold {z[f'days{lag}_{k}'].median():.0f}d")
all_ = D.index == D.index
for lab, m in (("all shock drops", all_),
               ("drop >= 12%", D["drop"] <= -0.12),
               ("drop >= 12%, vol >= 5x", (D["drop"] <= -0.12) & (D.volx >= 5)),
               ("was in an uptrend (like PXA)", D.up_before),
               ("uptrend + near 1y high", D.up_before & D.near_hi),
               ("uptrend + near high + drop >= 12%", D.up_before & D.near_hi & (D["drop"] <= -0.12)),
               ("uptrend + day 2 also down", D.up_before & (D.day2 < 0)),
               ("uptrend + drop >= 12% + day 2 down", D.up_before & (D["drop"] <= -0.12) & (D.day2 < 0)),
               ("uptrend + day 2 down + market healthy", D.up_before & (D.day2 < 0) & D.idx_ok),
               ("uptrend + day 2 down + no dividend", D.up_before & (D.day2 < 0) & ~D.payer),
               ("no dividend", ~D.payer), ("pays dividend", D.payer),
               ("market healthy", D.idx_ok), ("market weak", ~D.idx_ok),
               ("uptrend + market healthy + no dividend", D.up_before & D.idx_ok & ~D.payer)):
    print(f"== {lab}"); block(lab, m)
z = D[D.up_before]
print("\n   uptrend shock drops, short after day 2 + 25% trailing, by year:",
      ", ".join(f"{y}: {g['short2_t25'].mean():+.0%} (n={len(g)})" for y, g in z.groupby(z.date.dt.year)))
print("\n   biggest uptrend shock drops since 2018:")
print(z[z.date >= SPLIT].sort_values("drop").head(30)[["t", "date", "drop", "volx", "day2", "payer", "idx_ok", "r1_60", "r1_250", "short2_t25", "days2_t25"]]
      .to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
print("\n   PXA rows:"); print(D[D.t == "PXA.AX"].T.to_string())

z2 = D[D.up_before & (D.day2 < 0)]
print("\n   uptrend + day 2 down, short after day 2 + 25% trailing, by year:", ", ".join(f"{y}: {g['short2_t25'].mean():+.0%} (n={len(g)})" for y, g in z2.groupby(z2.date.dt.year)))
print(f"\n\n######## WARNING CANDLE before a drop: red, long upper wick, closes near the low, at a 60-day high, 1.5x+ volume (n={len(W)})")
for lab, Z, m in (("warning candle", W, W.up_before), ("any day (baseline)", B, B.up_before)):
    for per, pm in (("train", Z.date < SPLIT), ("test ", Z.date >= SPLIT)):
        z = Z[m & pm]
        print(f"   {lab:<20} {per} n={len(z):4d} | " + " | ".join(
            f"{hh}d med {z[f'r{hh}'].median():+5.1%} vs idx {z[f'x{hh}'].median():+5.1%} fell 15%+ {z[f'crash{hh}'].astype(float).mean():.0%}" for hh in (5, 20, 60, 120)))
