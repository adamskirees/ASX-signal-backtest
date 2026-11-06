"""How often does a beaten-down stock like WiseTech now double within 2 years?
WiseTech now: ~68% below its 3-year high, +56% above its 52-week low, back above its 200-day average.
Event (first qualifying day, then 1 year gap per stock): 50%+ below the 3-year high close, 30%+ above the 52-week low,
close above the 200-day avg, liquid (median turnover >= $500k; 'large' = >= $5m). Outcomes on closes over 2 years (504 days)."""
import numpy as np, pandas as pd
from asx_signals.config import load_watchlist
from asx_signals.data.bars import adjust, default_as_of
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
st = DataStore("data"); as_of = default_as_of(); H = 504
def run(dd_min=0.50, reb_min=0.30):
    rows = []
    for t in load_watchlist():
        d0 = st.load(t)
        if d0 is None or len(d0) < 900: continue
        d0 = d0[d0.index <= as_of]; c = adjust(d0).Close; C = c.to_numpy(); n = len(C)
        hi3 = c.rolling(756, min_periods=500).max(); lo1 = c.rolling(252).min(); s200 = moving_average(c, 200, "sma")
        turn = median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume}))
        cond = (c <= (1 - dd_min) * hi3) & (c >= (1 + reb_min) * lo1) & (c > s200) & (turn >= 500_000)
        last = -10**9
        for p in np.flatnonzero(cond.fillna(False).to_numpy()):
            if p - last < 252 or c.index[p] < pd.Timestamp("2005-01-01"): continue
            last = p
            path = C[p + 1:min(n, p + 1 + H)] / C[p] - 1
            full = len(path) >= H
            rows.append({"t": t[:-3], "date": c.index[p], "px": C[p], "dd": C[p] / hi3.iloc[p] - 1, "reb": C[p] / lo1.iloc[p] - 1,
                         "large": turn.iloc[p] >= 5_000_000, "full": full,
                         "doubled": bool((path >= 1.0).any()), "plus50": bool((path >= 0.5).any()),
                         "back_to_high": bool((C[p + 1:min(n, p + 1 + H)] >= hi3.iloc[p]).any()),
                         "halved": bool((path <= -0.5).any()), "minus30": bool((path <= -0.3).any()),
                         "ret_2y": path[-1] if len(path) else np.nan})
    return pd.DataFrame(rows)
def show(lab, D):
    D = D[D.full]
    if not len(D): print(f"   {lab:<46} n=0"); return
    print(f"   {lab:<46} n={len(D):3d} | doubled {D.doubled.mean():4.0%} | +50% {D.plus50.mean():4.0%} | back to 3y high {D.back_to_high.mean():4.0%}"
          f" | fell 30% {D.minus30.mean():4.0%} | halved {D.halved.mean():4.0%} | 2y median {D.ret_2y.median():+5.0%}")
D = run()
print(__doc__); print("Only events with a full 2 years of history afterwards are counted (so up to late 2024).\n")
show("all (50%+ off 3y high, +30% off low, >200d)", D)
show("  large (turnover >= $5m/day)", D[D.large])
show("  60%+ below 3y high", D[D.dd <= -0.60])
show("  60%+ below + large", D[(D.dd <= -0.60) & D.large])
show("  rebounded 50%+ off the low", D[D.reb >= 0.50])
show("  before 2018", D[D.date < "2018-01-01"]); show("  2018+", D[D.date >= "2018-01-01"])
print("\n   examples (large, full 2y):")
print(D[D.large & D.full].sort_values("date")[["t", "date", "px", "dd", "reb", "doubled", "halved", "ret_2y"]].to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
w = D[D.t == "WTC"]; print("\nWTC events:"); print(w.to_string(index=False))
