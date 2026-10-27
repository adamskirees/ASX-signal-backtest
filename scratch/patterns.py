"""WiseTech daily patterns (last 2 years) + the same rules tested across all liquid stocks.
Support / resistance = swing lows / highs (the extreme of a 21-day window, i.e. 10 days each side),
only usable once confirmed (10 days later) - no look-ahead. Entry = next open. 0.4% round-trip costs."""
import numpy as np, pandas as pd
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals.signals.filters import align_to
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
S = load_settings(); st = DataStore("data"); as_of = default_as_of()
K, ZONE, COST, SPLIT = 10, 0.02, 0.004, pd.Timestamp("2018-01-01")
bd = adjust(st.load(S.benchmark)); bc = bd.Close

def prep(d0):
    d0 = d0[d0.index <= as_of]; d = adjust(d0)
    o, h, l, c = d.Open, d.High, d.Low, d.Close; v = d0.Volume.astype(float)
    x = pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v})
    x["e20"], x["e50"] = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
    x["s50"], x["s200"] = moving_average(c, 50, "sma"), moving_average(c, 200, "sma")
    x["volx"] = v / v.rolling(20, min_periods=10).median().shift(1)
    w = to_weekly(d).Close
    x["wk_up"] = align_to(c.index, (moving_average(w, 10, "sma") > moving_average(w, 40, "sma")).astype(float)).fillna(0).astype(bool)
    x["liq"] = median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})) >= 500_000
    rng = (h - l).replace(0, np.nan); body = (c - o).abs()
    x["pos"] = (c - l) / rng                       # where the close sits in the day's range
    x["up_wick"] = (h - np.maximum(o, c)) / rng; x["lo_wick"] = (np.minimum(o, c) - l) / rng
    x["hammer"] = (x.lo_wick >= 0.55) & (x.pos >= 0.6)
    x["bull_engulf"] = (c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))
    x["bull_bar"] = (c > o) & (x.pos >= 0.6)
    x["shooting"] = (x.up_wick >= 0.55) & (x.pos <= 0.4)
    x["bear_engulf"] = (c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1)) & (o >= c.shift(1))
    # swing points, known K days after they happen
    sh = (h == h.rolling(2 * K + 1, center=True).max()); sl = (l == l.rolling(2 * K + 1, center=True).min())
    x["swing_hi"] = np.where(sh, h, np.nan); x["swing_lo"] = np.where(sl, l, np.nan)
    return x

def levels(x, t, kind, age_min=20, look=250):
    """confirmed swing levels before day t (index position), at least age_min days old"""
    col = "swing_hi" if kind == "hi" else "swing_lo"
    lo_i = max(0, t - look); hi_i = t - max(K, age_min)
    if hi_i <= lo_i: return np.array([])
    s = x[col].iloc[lo_i:hi_i].dropna()
    return s.to_numpy()

def events(t_name, x):
    out = []
    C, O, H, L = x.c.to_numpy(), x.o.to_numpy(), x.h.to_numpy(), x.l.to_numpy()
    n = len(x); last = {}
    def add(kind, p, **kw):
        if p + 1 >= n or p - last.get(kind, -999) < 10: return
        last[kind] = p
        e = O[p + 1]
        if not np.isfinite(e) or e <= 0: return
        r = {"t": t_name, "kind": kind, "date": x.index[p], "px": C[p], **kw}
        for hh in (10, 20, 60):
            q = p + 1 + hh
            if q < n: r[f"r{hh}"] = C[q] / e - 1
        out.append(r)
    for p in range(260, n):
        row = x.iloc[p]
        if not row.liq: continue
        sup = levels(x, p, "lo"); res = levels(x, p, "hi")
        # support test: low within 2% of a prior swing low (or pierced by < 3%) and closed back above it
        near_s = [s for s in sup if L[p] <= s * (1 + ZONE) and L[p] >= s * 0.97 and C[p] > s]
        near_r = [r for r in res if H[p] >= r * (1 - ZONE) and H[p] <= r * 1.03 and C[p] < r]
        if near_s:
            s = max(near_s); above = [r for r in res if r > C[p] * 1.02]
            tgt = min(above) if above else np.nan
            base = dict(level=s, target=tgt, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200))
            add("support touch", p, **base)
            if row.hammer or row.bull_engulf: add("support + hammer/engulfing", p, **base)
            if row.bull_bar: add("support + strong close", p, **base)
            if row.bull_bar and row.volx >= 1.5: add("support + strong close + volume", p, **base)
        if near_r:
            r = min(near_r)
            add("resistance touch", p, level=r, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200))
            if row.shooting or row.bear_engulf: add("resistance + shooting star/engulfing", p, level=r, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200))
        # breakout: close 1%+ above the highest prior swing high within 3% of price... i.e. clearing a resistance
        cleared = [r for r in res if C[p] > r * 1.01 and C[p - 1] <= r * 1.01]
        if cleared:
            r = max(cleared)
            add("breakout", p, level=r, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200), volx=row.volx)
            if row.volx >= 1.5: add("breakout + volume", p, level=r, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200))
        # moving average events
        if x.e20.iloc[p] > x.e50.iloc[p] and x.e20.iloc[p - 1] <= x.e50.iloc[p - 1]:
            add("20/50 EMA cross up", p, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200))
        if x.e20.iloc[p] < x.e50.iloc[p] and x.e20.iloc[p - 1] >= x.e50.iloc[p - 1]:
            add("20/50 EMA cross down", p, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200))
        if C[p] > x.s200.iloc[p] and C[p - 1] <= x.s200.iloc[p - 1]:
            add("reclaims 200-day", p, wk_up=bool(row.wk_up), above200=True)
        if x.s50.iloc[p] > x.s200.iloc[p] and x.s50.iloc[p - 1] <= x.s200.iloc[p - 1]:
            add("50/200 golden cross", p, wk_up=bool(row.wk_up), above200=bool(C[p] > row.s200))
    return out

def trade(x, p, stop_lvl, target, max_days=60):
    """long from next open; exit on a close below stop_lvl, a close at/above target, or after max_days"""
    C, O = x.c.to_numpy(), x.o.to_numpy(); n = len(C)
    e = O[p + 1]
    for q in range(p + 1, min(n, p + 1 + max_days)):
        if C[q] < stop_lvl: return C[q] / e - 1 - COST, "stop", q - p
        if np.isfinite(target) and C[q] >= target: return C[q] / e - 1 - COST, "target", q - p
    q = min(n - 1, p + max_days); return C[q] / e - 1 - COST, "time", q - p

# ---------------- WiseTech close-up
wx = prep(st.load("WTC.AX")); w2 = wx.loc["2024-10-01":]
print("== WTC swing highs / lows (10 days each side), last 2 years")
sw = w2[["swing_hi", "swing_lo"]].dropna(how="all")
print(sw.round(2).to_string())
ev = pd.DataFrame(events("WTC", wx)); ev = ev[ev.date >= "2024-10-01"]
for kind in ev.kind.unique():
    e = ev[ev.kind == kind]
    print(f"\n-- WTC {kind}: {len(e)}")
    cols = [c for c in ("date", "px", "level", "target", "wk_up", "above200", "r10", "r20", "r60") if c in e]
    print(e[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ---------------- universe test
allev = []
for t in load_watchlist():
    d0 = st.load(t)
    if d0 is None or len(d0) < 500: continue
    x = prep(d0)
    for r in events(t, x):
        if r["date"] < pd.Timestamp("2005-01-01"): continue
        p = x.index.get_loc(r["date"])
        if r["kind"].startswith("support"):
            r["tr"], r["why"], r["days"] = trade(x, p, r["level"] * 0.97, r.get("target", np.nan), 60)
        elif r["kind"].startswith("breakout"):
            r["tr"], r["why"], r["days"] = trade(x, p, r["level"] * 0.95, np.nan, 60)
        allev.append(r)
A = pd.DataFrame(allev)
# baseline: forward returns from every 10th liquid day
base = []
for t in load_watchlist():
    d0 = st.load(t)
    if d0 is None or len(d0) < 500: continue
    x = prep(d0); C, O = x.c.to_numpy(), x.o.to_numpy(); n = len(C)
    for p in range(260, n - 61, 10):
        if not x.liq.iloc[p] or x.index[p] < pd.Timestamp("2005-01-01"): continue
        base.append({"date": x.index[p], "r10": C[p + 11] / O[p + 1] - 1, "r20": C[p + 21] / O[p + 1] - 1, "r60": C[p + 61] / O[p + 1] - 1})
B = pd.DataFrame(base)
pf = lambda r: r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() and (r > 0).any() else np.nan
def line(z):
    s = f"n={len(z):5d}"
    for hh in (10, 20, 60):
        r = z[f"r{hh}"].dropna(); s += f" | {hh}d med {r.median():+5.1%} up {(r > 0).mean():3.0%}"
    if "tr" in z and z.tr.notna().any():
        r = z.tr.dropna(); s += f" || trade win {(r > 0).mean():3.0%} avg {r.mean():+5.1%} pf {pf(r):.2f} hold {z.days.median():.0f}d"
    return s
print("\n\n######## ALL STOCKS, 2005+ (liquid). Train <2018 | test 2018+")
print(f"   {'baseline (any day)':<44} train {line(B[B.date < SPLIT])}\n   {'':<44} test  {line(B[B.date >= SPLIT])}")
for kind in A.kind.unique():
    for lab, m in (("", A.kind == kind), (" + weekly up", (A.kind == kind) & A.wk_up), (" + weekly down", (A.kind == kind) & ~A.wk_up)):
        z = A[m]
        if len(z) < 30: continue
        print(f"   {kind + lab:<44} train {line(z[z.date < SPLIT])}\n   {'':<44} test  {line(z[z.date >= SPLIT])}")
