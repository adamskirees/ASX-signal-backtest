"""When does a move stop being noise and become a trend? ASX watchlist (liquid stocks), 2005+.
1. Cross-sectional: rank stocks by their past L-day return; does the top 20% beat the bottom 20% over the next month?
2. Same stock, sign only: after a rise vs a fall over L days, what does the stock do next (vs the index)?
3. Autocorrelation (ACF) of daily / weekly / monthly returns, and variance ratios.
4. Short-term timing inside a long trend: 1-week pullbacks vs 1-week pops in stocks already in an uptrend."""
import numpy as np, pandas as pd
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import median_turnover
pd.set_option("display.width", 220)
S = load_settings(); st = DataStore("data"); as_of = default_as_of()
SPLIT = pd.Timestamp("2018-01-01"); START = pd.Timestamp("2005-01-01")
C, LQ = {}, {}
for t in load_watchlist():
    d0 = st.load(t)
    if d0 is None or len(d0) < 300: continue
    d0 = d0[d0.index <= as_of]
    C[t] = adjust(d0).Close
    LQ[t] = median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})) >= 500_000
C = pd.DataFrame(C).sort_index(); LQ = pd.DataFrame(LQ).reindex(C.index).fillna(False).astype(bool)
C = C[C.index >= "2003-01-01"]; LQ = LQ.loc[C.index]
idx = adjust(st.load(S.benchmark)).Close.reindex(C.index).ffill()
dates = C.index
print(f"{C.shape[1]} stocks, {dates[0].date()} to {dates[-1].date()}\n")

def xsec(L, H=21, skip=0, step=None):
    step = step or H
    past = C.shift(skip) / C.shift(L) - 1          # return from t-L to t-skip
    fwd = C.shift(-H) / C - 1
    rows = []
    for i in range(0, len(dates), step):
        d = dates[i]
        if d < START: continue
        p, f, ok = past.iloc[i], fwd.iloc[i], LQ.iloc[i]
        m = ok & p.notna() & f.notna()
        if m.sum() < 40: continue
        p, f = p[m], f[m]; q = p.rank(pct=True)
        rows.append({"date": d, "spread": f[q >= 0.8].mean() - f[q <= 0.2].mean(), "ic": p.rank().corr(f.rank())})
    return pd.DataFrame(rows)

def summ(df, col, scale=1):
    x = df[col] * scale
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan
    return f"{x.mean():+6.2%} t={t:+5.1f} pos {(x > 0).mean():3.0%}" if col == "spread" else f"{x.mean():+.3f} t={t:+5.1f}"

print("== 1. Rank stocks by past return; top 20% minus bottom 20%, next 21 trading days (~1 month)")
print(f"   {'lookback':<26} {'train <2018: spread / month':<34} {'IC':<16} {'test 2018+: spread / month':<34} IC")
for lab, L, skip in (("1 week (5d)", 5, 0), ("2 weeks (10d)", 10, 0), ("1 month (21d)", 21, 0), ("3 months (63d)", 63, 0),
                     ("6 months (126d)", 126, 0), ("12 months (252d)", 252, 0), ("3m skipping last month", 63, 21),
                     ("6m skipping last month", 126, 21), ("12m skipping last month", 252, 21)):
    r = xsec(L, 21, skip); a, b = r[r.date < SPLIT], r[r.date >= SPLIT]
    print(f"   {lab:<26} {summ(a, 'spread'):<34} {summ(a, 'ic'):<16} {summ(b, 'spread'):<34} {summ(b, 'ic')}")
print("\n   ...and for the next 5 trading days (1 week), re-ranked weekly")
for lab, L in (("1 week (5d)", 5), ("2 weeks (10d)", 10), ("1 month (21d)", 21), ("3 months (63d)", 63), ("6 months (126d)", 126)):
    r = xsec(L, 5, 0, 5); a, b = r[r.date < SPLIT], r[r.date >= SPLIT]
    print(f"   {lab:<26} {summ(a, 'spread'):<34} {summ(a, 'ic'):<16} {summ(b, 'spread'):<34} {summ(b, 'ic')}")

print("\n== 2. Same stock: after its past L-day return was up vs down, next 21 days vs the index (median of stock-months)")
fwd = (C.shift(-21) / C - 1).sub(idx.shift(-21) / idx - 1, axis=0)
for lab, L in (("1 week", 5), ("1 month", 21), ("3 months", 63), ("6 months", 126), ("12 months", 252)):
    past = C / C.shift(L) - 1
    out = []
    for per, m_ in (("train", (dates >= START) & (dates < SPLIT)), ("test ", dates >= SPLIT)):
        sel = np.zeros(len(dates), bool); sel[::21] = True; sel &= m_
        p, f, ok = past[sel].stack(), fwd[sel].stack(), LQ[sel].stack()
        df = pd.DataFrame({"p": p, "f": f, "ok": ok}).dropna(); df = df[df.ok]
        up, dn = df[df.p > 0].f, df[df.p <= 0].f
        out.append(f"{per}: after up {up.mean():+5.2%} (n={len(up)}) | after down {dn.mean():+5.2%} | gap {up.mean() - dn.mean():+5.2%}")
    print(f"   {lab:<10} " + "   ".join(out))

print("\n== 3. Autocorrelation (median across stocks, liquid days). Positive = moves continue, negative = moves reverse")
lr = np.log(C).diff().where(LQ)
def acf(series_df, lags):
    res = {}
    for k in lags:
        v = []
        for t in series_df:
            s = series_df[t].dropna()
            if len(s) > 100: v.append(s.autocorr(k))
        res[k] = np.nanmedian(v)
    return res
for lab, df_, lags in (("daily returns, lag (days)", lr, (1, 2, 3, 5, 10)),
                       ("weekly returns, lag (weeks)", np.log(C).resample("W-FRI").last().diff(), (1, 2, 4, 8, 13)),
                       ("monthly returns, lag (months)", np.log(C).resample("ME").last().diff(), (1, 2, 3, 6, 9, 12))):
    for per, sl in (("train", slice(START, SPLIT - pd.Timedelta(days=1))), ("test ", slice(SPLIT, None))):
        a = acf(df_.loc[sl], lags)
        print(f"   {lab:<30} {per}: " + "  ".join(f"{k}:{v:+.3f}" for k, v in a.items()))
print("\n   variance ratio VR(k) = var(k-day return) / (k x var(1-day)); >1 trending, <1 mean-reverting (median across stocks)")
for per, sl in (("train", slice(START, SPLIT - pd.Timedelta(days=1))), ("test ", slice(SPLIT, None))):
    l1 = np.log(C.loc[sl])
    vr = {}
    for k in (5, 21, 63, 126, 252):
        v = []
        for t in l1:
            s = l1[t].where(LQ.loc[sl, t]).dropna()
            if len(s) < 3 * k + 100: continue
            r1 = s.diff().dropna(); rk = (s - s.shift(k)).dropna()
            v.append(rk.var() / (k * r1.var()))
        vr[k] = np.median(v)
    print(f"   {per}: " + "  ".join(f"{k}d:{v:.2f}" for k, v in vr.items()))

print("\n== 4. Short-term timing inside a long trend: among stocks with 6m return > 0 AND above their 200-day avg,")
print("   rank by 1-week return; bottom 20% (pullback) vs top 20% (pop), next 21 days. Re-ranked weekly.")
s200 = C.rolling(200, min_periods=150).mean()
past5 = C / C.shift(5) - 1; past126 = C / C.shift(126) - 1; f21 = C.shift(-21) / C - 1
for lab, uni in (("in an uptrend", (past126 > 0) & (C > s200)), ("in a downtrend", (past126 < 0) & (C < s200))):
    rows = []
    for i in range(0, len(dates), 5):
        d = dates[i]
        if d < START: continue
        m = LQ.iloc[i] & uni.iloc[i] & past5.iloc[i].notna() & f21.iloc[i].notna()
        if m.sum() < 30: continue
        p, f = past5.iloc[i][m], f21.iloc[i][m]; q = p.rank(pct=True)
        rows.append({"date": d, "pull": f[q <= 0.2].mean(), "pop": f[q >= 0.8].mean(), "all": f.mean()})
    r = pd.DataFrame(rows)
    for per, rr in (("train", r[r.date < SPLIT]), ("test ", r[r.date >= SPLIT])):
        dd = rr["pull"] - rr["pop"]; t = dd.mean() / (dd.std() / np.sqrt(len(dd)))
        print(f"   {lab:<15} {per}: pullback {rr.pull.mean():+5.2%} | pop {rr["pop"].mean():+5.2%} | all {rr['all'].mean():+5.2%} | pullback minus pop {dd.mean():+5.2%} (t={t:+.1f}, overlapping)")
