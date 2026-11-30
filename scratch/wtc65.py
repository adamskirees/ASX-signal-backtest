"""Odds of WTC reaching $65 (+x%) from today's close. Three views:
1) volatility model (WTC's own recent vol), 2) WTC history, 3) all liquid stocks after a similar run."""
import numpy as np, pandas as pd
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average
from math import log, sqrt, erf
N = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
S = load_settings(); st = DataStore("data"); as_of = default_as_of()
st.update(["WTC.AX"])
w = adjust(st.load("WTC.AX")); w = w[w.index <= as_of]
c, h, l = w.Close, w.High, w.Low
p0 = c.iloc[-1]; T = 65.0; up = T / p0 - 1
print(f"WTC last close {p0:.2f} on {c.index[-1].date()}  target {T} = {up:+.1%}")
print("last 25 closes:", " ".join(f"{x:.2f}" for x in c.iloc[-25:]))
r = np.log(c).diff().dropna()
for n in (20, 60, 250):
    print(f"realised vol {n}d: {r.iloc[-n:].std()*sqrt(252):.0%}")
print("\n== 1) volatility model (no drift). touch = barrier-hit prob")
for vn in (20, 60):
    sig = r.iloc[-vn:].std() * sqrt(252)
    for d, lab in ((21, "1 month"), (42, "2 months"), (63, "3 months"), (126, "6 months")):
        t = d / 252; z = log(T / p0) / (sig * sqrt(t))
        pc = 1 - N(z); print(f"   vol({vn}d)={sig:.0%} {lab:<9} close above $65 {pc:.0%}   touch $65 at some point {min(1, 2*pc):.0%}")
def fwd(cc, hh, ll, i, d, upx, dnx):
    e = cc.iloc[i]; H = hh.iloc[i+1:i+1+d]; L = ll.iloc[i+1:i+1+d]
    hu = H[H >= e*(1+upx)]; ld = L[L <= e*(1-dnx)]
    a = hu.index[0] if len(hu) else None; b = ld.index[0] if len(ld) else None
    first = "up" if a is not None and (b is None or a <= b) else ("down" if b is not None else "none")
    return a is not None, first
print(f"\n== 2) WTC's own history since 2016: hit +{up:.1%} (intraday high) within N days")
rows = []
r21 = c / c.shift(21) - 1
for i in range(len(c) - 130):
    if c.index[i] < pd.Timestamp("2016-01-01"): continue
    rows.append({"d": c.index[i], "run": r21.iloc[i], **{f"h{d}": fwd(c, h, l, i, d, up, 0.15)[0] for d in (21, 63, 126)},
                 "first63": fwd(c, h, l, i, 63, up, 0.15)[1]})
D = pd.DataFrame(rows)
for lab, m in (("all days", D.run.notna()), ("after a +30% month", D.run >= 0.30)):
    d = D[m]
    print(f"   {lab:<20} n={len(d):5d}  1m {d.h21.mean():.0%}  3m {d.h63.mean():.0%}  6m {d.h126.mean():.0%}  "
          f"| within 3m, +{up:.0%} came before -15%: {(d.first63=='up').mean():.0%}, -15% first {(d.first63=='down').mean():.0%}")
print(f"\n== 3) all liquid stocks (turnover > $5m/day), 2010+, after a +35% month while in an uptrend (20 EMA > 50 EMA)")
out = []
for t in load_watchlist():
    d0 = st.load(t)
    if d0 is None or len(d0) < 400: continue
    d0 = d0[d0.index <= as_of]; a = adjust(d0); cc, hh, ll = a.Close, a.High, a.Low
    to = (d0.Close * d0.Volume).rolling(60).median()
    run = cc / cc.shift(21) - 1; tr = moving_average(cc, 20, "ema") > moving_average(cc, 50, "ema")
    last = -999
    for i in np.flatnonzero(((run >= 0.35) & tr & (to > 5e6)).to_numpy()):
        if i - last < 21 or i + 130 >= len(cc) or cc.index[i] < pd.Timestamp("2010-01-01"): continue
        last = i
        rec = {"t": t, "d": cc.index[i]}
        for dd in (21, 63, 126): rec[f"h{dd}"] = fwd(cc, hh, ll, i, dd, up, 0.15)[0]
        rec["first63"] = fwd(cc, hh, ll, i, 63, up, 0.15)[1]
        rec["r63"] = cc.iloc[i+63] / cc.iloc[i] - 1
        out.append(rec)
O = pd.DataFrame(out)
for lab, m in (("all", O.d.notna()), ("2018+", O.d >= pd.Timestamp("2018-01-01"))):
    o = O[m]
    print(f"   {lab:<6} n={len(o):4d}  hit +{up:.0%}: 1m {o.h21.mean():.0%}  3m {o.h63.mean():.0%}  6m {o.h126.mean():.0%} | "
          f"within 3m up-first {(o.first63=='up').mean():.0%}, -15%-first {(o.first63=='down').mean():.0%} | 3m later median {o.r63.median():+.0%}")
