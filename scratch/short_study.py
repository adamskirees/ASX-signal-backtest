"""Short-side stacking study. Base signal: daily 20/50 EMA death cross (and, separately, the weekly
10/40 SMA death cross). Each short: enter next open, cover at the next open after the 20 EMA closes
back above the 50 EMA (weekly base: 10 back above 40), or a 15% stop (close 15% above entry), or
250 trading days. 0.4% round-trip costs; borrow costs ignored. Filters are evaluated point-in-time."""
import itertools
import numpy as np
import pandas as pd

from asx_signals import dividends as divs
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, to_weekly
from asx_signals.signals.indicators import moving_average, median_turnover
from asx_signals.signals.filters import align_to

S = load_settings()
from asx_signals.data.store import DataStore
st = DataStore("data")
COST, STOP, MAXH = 0.004, 0.15, 250
SPLIT = pd.Timestamp("2018-01-01")
hist = pd.read_csv("fund_history.csv", parse_dates=["date"])

bd = adjust(st.load(S.benchmark))
bc = bd["Close"]
bw = to_weekly(bd)["Close"]
b10, b40 = moving_average(bw, 10, "sma"), moving_average(bw, 40, "sma")
idx_feat = pd.DataFrame({
    "idx_below40": align_to(bc.index, (bw < b40).astype(float)),
    "idx_wk_down": align_to(bc.index, (b10 < b40).astype(float)),
    "idx_40_falling": align_to(bc.index, (b40 < b40.shift(4)).astype(float)),
    "idx_below200d": (bc < moving_average(bc, 200, "sma")).astype(float),
}).fillna(0).astype(bool)

def trades_for(t, d, base):
    d = adjust(d)
    if len(d) < 300:
        return []
    c, o = d["Close"], d["Open"]
    w = to_weekly(d)["Close"]
    w10, w40 = moving_average(w, 10, "sma"), moving_average(w, 40, "sma")
    if base == "daily":
        f, s = moving_average(c, 20, "ema"), moving_average(c, 50, "ema")
        down = f < s
    else:
        down = align_to(c.index, (w10 < w40).astype(float)).fillna(0).astype(bool)
    entry = down & ~down.shift(1, fill_value=True)
    feat = pd.DataFrame(index=c.index)
    feat["wk_down"] = align_to(c.index, (w10 < w40).astype(float)).fillna(0).astype(bool)
    feat["wk40_falling"] = align_to(c.index, (w40 < w40.shift(4)).astype(float)).fillna(0).astype(bool)
    feat["below_40w"] = align_to(c.index, (w < w40).astype(float)).fillna(0).astype(bool)
    feat["below_200d"] = c < moving_average(c, 200, "sma")
    ic = bc.reindex(c.index).ffill()
    feat["rs_weak_26w"] = (c / c.shift(126) - 1) < (ic / ic.shift(126) - 1)
    feat["mom_neg_6m"] = (c / c.shift(126) - 1) < -0.10
    feat["was_uptrend"] = moving_average(c, 200, "sma") > moving_average(c, 200, "sma").shift(250)
    dv = divs.dividend_history(st.load(t)).reindex(c.index).fillna(0.0)
    raw_close = st.load(t)["Close"].reindex(c.index)
    feat["non_payer"] = dv.rolling("365D").sum() <= 0
    feat["liquid"] = median_turnover(pd.DataFrame({"Close": raw_close, "Volume": d["Volume"]})) >= 500_000
    h = hist[hist["ticker"] == t].set_index("date")["total"].sort_index()
    fund = h.reindex(c.index.union(h.index)).ffill().reindex(c.index) if len(h) else pd.Series(np.nan, index=c.index)
    feat["fund"] = fund
    feat = feat.join(idx_feat.reindex(c.index).ffill().fillna(False))
    out, i, n = [], 0, len(c)
    idx = list(c.index)
    ent_pos = np.flatnonzero(entry.to_numpy())
    last_exit = -1
    for p in ent_pos:
        if p <= last_exit or p + 1 >= n or not feat["liquid"].iloc[p]:
            continue
        e_px = o.iloc[p + 1]
        if not np.isfinite(e_px) or e_px <= 0:
            continue
        x = None
        for q in range(p + 1, min(n, p + 1 + MAXH)):
            if c.iloc[q] >= e_px * (1 + STOP) or not down.iloc[q]:
                x = q + 1 if q + 1 < n else q
                break
        if x is None:
            x = min(n - 1, p + 1 + MAXH)
        x_px = o.iloc[x] if x > p + 1 else c.iloc[x]
        ret = 1 - x_px / e_px - COST                 # short return: (entry - exit) / entry
        i0, i1 = ic.iloc[p + 1], ic.iloc[x]
        out.append({"ticker": t, "date": idx[p], "ret": ret, "idx_ret": i1 / i0 - 1 if i0 else np.nan,
                    "days": x - p, **{k: feat[k].iloc[p] for k in feat.columns if k != "liquid"}})
        last_exit = x
    return out

FILTERS = ["wk_down", "wk40_falling", "below_40w", "below_200d", "rs_weak_26w", "mom_neg_6m", "was_uptrend",
           "non_payer", "idx_below40", "idx_wk_down", "idx_40_falling", "idx_below200d"]
pf = lambda x: x[x > 0].sum() / -x[x < 0].sum() if (x < 0).any() and (x > 0).any() else np.nan

def stats(df):
    r = df["ret"]
    return len(r), (r > 0).mean() if len(r) else np.nan, r.mean() if len(r) else np.nan, pf(r)

for base in ("daily", "weekly"):
    rows = []
    for t in load_watchlist():
        d = st.load(t)
        if d is not None and not d.empty:
            rows += trades_for(t, d, base)
    T = pd.DataFrame(rows)
    T = T[T["date"] >= "2003-01-01"]
    tr, te = T[T["date"] < SPLIT], T[T["date"] >= SPLIT]
    print(f"\n################ BASE: {base} death cross shorts  (n={len(T)}; cover when the trend turns back up, 15% stop)")
    b_tr, b_te = stats(tr), stats(te)
    print(f"  baseline           train n={b_tr[0]:4d} win {b_tr[1]:.0%} avg {b_tr[2]:+.1%} pf {b_tr[3]:.2f} | "
          f"test n={b_te[0]:4d} win {b_te[1]:.0%} avg {b_te[2]:+.1%} pf {b_te[3]:.2f}")
    res = []
    for k in (1, 2, 3):
        for combo in itertools.combinations(FILTERS, k):
            m_tr = tr[list(combo)].all(axis=1); m_te = te[list(combo)].all(axis=1)
            a, b = stats(tr[m_tr]), stats(te[m_te])
            if a[0] < 40 or b[0] < 40:
                continue
            res.append((combo, a, b))
    # rank by the worse of the two periods' profit factor (must hold in both)
    res.sort(key=lambda x: -min(x[1][3] if x[1][3] == x[1][3] else 0, x[2][3] if x[2][3] == x[2][3] else 0))
    print("  top stacks (ranked by the weaker period's profit factor; n>=40 in each period):")
    for combo, a, b in res[:15]:
        print(f"   {' + '.join(combo):<55} train n={a[0]:4d} win {a[1]:.0%} avg {a[2]:+.1%} pf {a[3]:.2f} | "
              f"test n={b[0]:4d} win {b[1]:.0%} avg {b[2]:+.1%} pf {b[3]:.2f}")
    print("  single filters:")
    for combo, a, b in [r for r in res if len(r[0]) == 1]:
        print(f"   {combo[0]:<20} train n={a[0]:4d} win {a[1]:.0%} avg {a[2]:+.1%} pf {a[3]:.2f} | "
              f"test n={b[0]:4d} win {b[1]:.0%} avg {b[2]:+.1%} pf {b[3]:.2f}")
    # fundamentals (only scored stocks, 2016+)
    F = T[T["fund"].notna() & (T["date"] >= "2016-01-01")]
    print(f"  fundamentals (scored stocks only, 2016+, n={len(F)}):")
    for lab, m in (("all scored", F["fund"].notna()), ("fund < 40", F["fund"] < 40), ("fund 40-60", F["fund"].between(40, 60)),
                   ("fund > 60", F["fund"] > 60)):
        a = stats(F[m]); print(f"   {lab:<12} n={a[0]:4d} win {a[1]:.0%} avg {a[2]:+.1%} pf {a[3]:.2f}")
    best = res[0][0] if res else ()
    if best:
        m = F[list(best)].all(axis=1)
        for lab, mm in (("best stack, fund < 40", m & (F["fund"] < 40)), ("best stack, fund >= 40", m & (F["fund"] >= 40))):
            a = stats(F[mm]); print(f"   {lab:<24} n={a[0]:4d} win {a[1]:.0%} avg {a[2]:+.1%} pf {a[3]:.2f}")
        bt = T[T[list(best)].all(axis=1)]
        print("  best stack by year:", ", ".join(f"{y}: {g['ret'].mean():+.1%} (n={len(g)})" for y, g in bt.groupby(bt['date'].dt.year)))
