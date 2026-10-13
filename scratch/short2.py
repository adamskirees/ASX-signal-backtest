"""Mirror of the live trend strategy, short side: daily 20/50 EMA down AND weekly 10/40 down
(whichever turns last), optional 40-week falling, optional '3 red candles, -5.5% or more' event.
Two cover rules: daily (20 EMA back above 50) or weekly (10-week back above 40-week).
Short return = 1 - exit/entry - 0.4% costs (borrow ignored). Point-in-time weekly values."""
import itertools
import numpy as np
import pandas as pd
from asx_signals import dividends as divs
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.data.store import DataStore
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals.signals.filters import align_to

S = load_settings(); st = DataStore("data")
COST, MAXH, SPLIT = 0.004, 750, pd.Timestamp("2018-01-01")
hist = pd.read_csv("fund_history.csv", parse_dates=["date"])
bd = adjust(st.load(S.benchmark)); bc = bd["Close"]; bw = to_weekly(bd)["Close"]
b40 = moving_average(bw, 40, "sma")
idx_below40 = align_to(bc.index, (bw < b40).astype(float)).fillna(0).astype(bool)

def wk(c_index, w_series):
    return align_to(c_index, w_series.astype(float)).fillna(0).astype(bool)

def run(t, d0, entry_kind, cover, stop):
    d = adjust(d0); c, o = d["Close"], d["Open"]
    if len(c) < 400:
        return []
    e20, e50 = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
    w = to_weekly(d)["Close"]; w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    daily_dn = (e20 < e50)
    wk_dn = wk(c.index, w10 < w40)
    w40_fall = wk(c.index, w40 < w40.shift(4))
    state = daily_dn & wk_dn
    red = (c < c.shift(1))
    three_red = red & red.shift(1, fill_value=False) & red.shift(2, fill_value=False) & (c / c.shift(3) - 1 <= -0.055)
    recent_red = three_red.astype(int).rolling(5, min_periods=1).max().astype(bool)
    if entry_kind == "state":
        ent = state & ~state.shift(1, fill_value=True)
    elif entry_kind == "state+40fall":
        s2 = state & w40_fall; ent = s2 & ~s2.shift(1, fill_value=True)
    elif entry_kind == "state+3red":
        ent = state & ~state.shift(1, fill_value=True) & recent_red
    elif entry_kind == "3red in downtrend":
        ent = three_red & state & w40_fall
    if cover == "daily":
        still = daily_dn
    else:
        still = wk_dn
    liquid = median_turnover(pd.DataFrame({"Close": d0["Close"], "Volume": d0["Volume"]})) >= 500_000
    dv = divs.dividend_history(d0).reindex(c.index).fillna(0.0)
    nonpay = dv.rolling("365D").sum() <= 0
    h = hist[hist["ticker"] == t].set_index("date")["total"].sort_index()
    fund = h.reindex(c.index.union(h.index)).ffill().reindex(c.index) if len(h) else pd.Series(np.nan, index=c.index)
    ib = idx_below40.reindex(c.index).ffill().fillna(False)
    ic = bc.reindex(c.index).ffill()
    out, last_exit, n = [], -1, len(c)
    for p in np.flatnonzero(ent.to_numpy()):
        if p <= last_exit or p + 1 >= n or not liquid.iloc[p] or c.index[p] < pd.Timestamp("2003-01-01"):
            continue
        e = o.iloc[p + 1]
        if not np.isfinite(e) or e <= 0:
            continue
        x = None
        for q in range(p + 1, min(n, p + 1 + MAXH)):
            if (stop and c.iloc[q] >= e * (1 + stop)) or not still.iloc[q]:
                x = min(q + 1, n - 1); break
        open_ = x is None
        if x is None:
            x = min(n - 1, p + 1 + MAXH)
        xp = o.iloc[x] if (x > p + 1 and not open_) else c.iloc[x]
        out.append({"t": t, "date": c.index[p], "exit": c.index[x], "ret": 1 - xp / e - COST, "days": x - p,
                    "open": open_, "nonpay": nonpay.iloc[p], "fund": fund.iloc[p], "idx_weak": ib.iloc[p],
                    "idx_ret": ic.iloc[x] / ic.iloc[p + 1] - 1})
        last_exit = x
    return out

pf = lambda r: r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() and (r > 0).any() else np.nan
def line(df):
    r = df["ret"]
    return f"n={len(r):4d} win {(r>0).mean():.0%} avg {r.mean():+.1%} med {r.median():+.1%} pf {pf(r):.2f} hold {df['days'].median():.0f}d" if len(r) else "n=0"

data = {t: st.load(t) for t in load_watchlist()}
data = {t: d for t, d in data.items() if d is not None and not d.empty}
print("Mirror-of-trend shorts. Train <2018 | test 2018+. Costs 0.4%, borrow ignored.\n")
best = {}
for entry_kind in ("state", "state+40fall", "state+3red", "3red in downtrend"):
    for cover, stop in (("daily", None), ("daily", 0.15), ("weekly", None), ("weekly", 0.20)):
        rows = []
        for t, d in data.items():
            rows += run(t, d, entry_kind, cover, stop)
        T = pd.DataFrame(rows)
        if T.empty:
            continue
        tr, te = T[T.date < SPLIT], T[T.date >= SPLIT]
        name = f"{entry_kind} | cover {cover}{' + ' + str(int(stop*100)) + '% stop' if stop else ''}"
        print(f"== {name}")
        print(f"   all        train {line(tr)}\n              test  {line(te)}")
        for lab, m in (("no dividend", T.nonpay), ("index weak (<40w)", T.idx_weak), ("index strong", ~T.idx_weak),
                       ("no div + fund<40", T.nonpay & (T.fund < 40))):
            a, b = T[m & (T.date < SPLIT)], T[m & (T.date >= SPLIT)]
            print(f"   {lab:<18} train {line(a)}\n   {'':<18} test  {line(b)}")
        best[name] = T
        print()

# examples: WTC and SEK under the most 'trend-like' version
key = "state+40fall | cover weekly + 20% stop"
T = best.get(key)
if T is not None:
    print(f"\n== Examples ({key})")
    for t in ("WTC.AX", "SEK.AX", "XRO.AX", "REA.AX", "NXT.AX", "PLS.AX"):
        e = T[T.t == t].sort_values("date").tail(4)
        for r in e.itertuples():
            print(f"   {t[:-3]:<4} short {r.date.date()} -> {'still open' if r.open else 'covered ' + str(r.exit.date())}: {r.ret:+.1%} (index {r.idx_ret:+.1%}), {r.days} days")
    by_year = T.groupby(T.date.dt.year)["ret"].agg(["count", "mean"])
    print("   by year:", ", ".join(f"{y}: {m:+.1%} (n={n})" for y, (n, m) in by_year.iterrows()))
