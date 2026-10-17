"""WiseTech-type week: a beaten-down stock (weekly 10 < 40, 15%+ below its 200-day) rises two days in a row,
+10% or more over the two days, each day on 2x+ normal volume (20-day median).
Entry = close of day 2. Outcome over the next 120 trading days (~6 months), on closes:
  race: did it reach +20% before -10%, or -10% first, or neither?"""
import numpy as np, pandas as pd
from asx_signals import dividends as divs
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals.signals.filters import align_to
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
S = load_settings(); st = DataStore("data"); as_of = default_as_of()
SPLIT = pd.Timestamp("2018-01-01"); H = 120
bd = adjust(st.load(S.benchmark)); bw = to_weekly(bd).Close; idx_ok_w = (bw >= moving_average(bw, 40, "sma")).astype(float)
def run(min2=0.10, volk=2.0, below=0.15, need_dn=True):
    rows, base = [], []
    for t in load_watchlist():
        d0 = st.load(t)
        if d0 is None or len(d0) < 400: continue
        d0 = d0[d0.index <= as_of]; d = adjust(d0); c = d.Close; v = d0.Volume.astype(float)
        r = c.pct_change(); vx = v / v.rolling(20, min_periods=10).median().shift(1)
        s200 = moving_average(c, 200, "sma")
        w = to_weekly(d).Close; wdn = align_to(c.index, (moving_average(w, 10, "sma") < moving_average(w, 40, "sma")).astype(float)).fillna(0).astype(bool)
        liq = (median_turnover(pd.DataFrame({"Close": d0.Close, "Volume": d0.Volume})) >= 500_000)
        pay = divs.dividend_history(d0).reindex(c.index).fillna(0).rolling("365D").sum() > 0
        iok = align_to(c.index, idx_ok_w).fillna(0).astype(bool)
        two = c / c.shift(2) - 1
        cond = (r > 0) & (r.shift(1) > 0) & (two >= min2) & (vx >= volk) & (vx.shift(1) >= volk) \
               & (c.shift(2) <= (1 - below) * s200.shift(2)) & liq.shift(2, fill_value=False)
        if need_dn: cond &= wdn.shift(2, fill_value=False)
        C = c.to_numpy(); n = len(C); last = -999
        def outcome(p):
            e = C[p]; path = C[p + 1:min(n, p + 1 + H)] / e - 1
            if len(path) < 20: return None
            up = np.flatnonzero(path >= 0.20); dn = np.flatnonzero(path <= -0.10)
            fu = up[0] if len(up) else 10**9; fd = dn[0] if len(dn) else 10**9
            race = "up20 first" if fu < fd else ("down10 first" if fd < fu else "neither")
            return {"race": race, "hit_up20": len(up) > 0, "hit_dn10": len(dn) > 0, "ret_end": path[-1],
                    "full": len(path) == H, "days_up": fu if len(up) else np.nan, "days_dn": fd if len(dn) else np.nan}
        for p in np.flatnonzero(cond.fillna(False).to_numpy()):
            if p - last < 60 or c.index[p] < pd.Timestamp("2005-01-01"): continue
            o = outcome(p)
            if o is None: continue
            last = p
            rows.append({"t": t[:-3], "date": c.index[p], "two": two.iloc[p], "vx1": vx.iloc[p - 1], "vx2": vx.iloc[p],
                         "below200": c.iloc[p - 2] / s200.iloc[p - 2] - 1, "payer": bool(pay.iloc[p]), "idx_ok": bool(iok.iloc[p]), **o})
        # baseline: any day with the same beaten-down condition (no surge), every 20 days
        bcond = (c <= (1 - below) * s200) & liq & (wdn if need_dn else True)
        for p in np.flatnonzero(bcond.fillna(False).to_numpy())[::20]:
            if c.index[p] < pd.Timestamp("2005-01-01"): continue
            o = outcome(p)
            if o: base.append({"date": c.index[p], **o})
    return pd.DataFrame(rows), pd.DataFrame(base)
def show(lab, D):
    if D.empty: print(f"   {lab:<44} n=0"); return
    rc = D.race.value_counts(normalize=True)
    print(f"   {lab:<44} n={len(D):4d} | +20% first {rc.get('up20 first', 0):4.0%} | -10% first {rc.get('down10 first', 0):4.0%} | neither {rc.get('neither', 0):4.0%}"
          f" || ever +20% {D.hit_up20.mean():4.0%} | ever -10% {D.hit_dn10.mean():4.0%} | 6m median {D.ret_end.median():+6.1%}")
D, B = run()
print(__doc__)
print("== WiseTech-type surge (2 up days, +10%+ total, both 2x+ volume, weekly down, 15%+ below 200-day)")
show("all", D); show("  before 2018", D[D.date < SPLIT]); show("  2018+", D[D.date >= SPLIT])
show("  market healthy", D[D.idx_ok]); show("  market weak", D[~D.idx_ok])
show("  pays dividend", D[D.payer]); show("  no dividend", D[~D.payer])
show("  two-day gain 10-15%", D[D.two < 0.15]); show("  two-day gain 15%+", D[D.two >= 0.15])
show("  20%+ below 200-day before", D[D.below200 <= -0.20])
print("\n== Same beaten-down stocks on an ordinary day (baseline)")
show("baseline (weekly down, 15%+ below 200-day)", B)
print("\n== Looser / tighter versions")
for kw, lab in ((dict(min2=0.08, volk=1.5), "+8%, 1.5x volume"), (dict(min2=0.12, volk=2.5), "+12%, 2.5x volume"),
                (dict(min2=0.10, volk=2.0, below=0.10), "only 10%+ below 200-day"), (dict(min2=0.10, volk=2.0, need_dn=False), "any trend, 15%+ below 200-day")):
    d2, b2 = run(**kw); show(lab, d2)
print("\n== Events since 2023 (6m outcome where known)")
print(D[D.date >= "2023-01-01"].sort_values("date")[["t", "date", "two", "vx1", "vx2", "below200", "race", "ret_end", "full"]]
      .to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
