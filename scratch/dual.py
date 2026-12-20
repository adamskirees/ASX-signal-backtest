"""'Dual signal': a daily trend BUY (daily_fast_wk_state) backed by a weekly_long_state BUY close in time.
Compare trend entries with / without a weekly BUY in the window, trade-level (trend strategy's own exit) and
fixed-horizon returns from the next open, vs the ASX 200. Train <2018 / test 2018+. Plus the live log list."""
import io, subprocess
import numpy as np, pandas as pd
from asx_signals.config import load_settings, load_watchlist
from asx_signals.data.bars import adjust, default_as_of
from asx_signals.data.store import DataStore
from asx_signals.signals.strategy import build_signals
S = load_settings(); st = DataStore("data"); as_of = default_as_of(); SPLIT = pd.Timestamp(S.train_test_split)
st.update(load_watchlist() + [S.benchmark])
bd = st.load(S.benchmark); bc = adjust(bd)["Close"]
CT, CW = S.strategies["daily_fast_wk_state"], S.strategies["weekly_long_state"]
rows = []
for t in load_watchlist():
    raw = st.load(t)
    if raw is None or len(raw) < 400: continue
    raw = raw[raw.index <= as_of]
    bt, sgt = build_signals(raw, CT, as_of, bd)
    bw, sgw = build_signals(raw, CW, as_of, bd)
    te = bt.index[sgt["long_entry"].fillna(False).astype(bool).to_numpy()]
    tx = bt.index[sgt["long_exit"].fillna(False).astype(bool).to_numpy()]
    we = bw.index[sgw["long_entry"].fillna(False).astype(bool).to_numpy()]   # Friday labels
    o, c = bt["Open"], bt["Close"]; idx = bt.index
    for d in te:
        p = idx.get_loc(d)
        if p + 1 >= len(idx) or d < pd.Timestamp("2005-01-01"): continue
        e = o.iloc[p + 1]
        if not np.isfinite(e) or e <= 0: continue
        nx = tx[tx > d]
        if len(nx):
            q = idx.get_loc(nx[0]); xr = (o.iloc[q + 1] if q + 1 < len(idx) else c.iloc[-1]) / e - 1; hold = q - p
        else:
            xr = c.iloc[-1] / e - 1; hold = len(idx) - 1 - p
        gap = lambda lo, hi: bool(((we >= d - pd.Timedelta(days=lo)) & (we <= d + pd.Timedelta(days=hi))).any())
        rec = dict(t=t, d=d, trade=xr, hold=hold,
                   w_before28=gap(28, 0), w_after7=gap(0, 7) and not gap(28, 0), w_after28=gap(0, 28) and not gap(28, 0),
                   w_any=gap(28, 28))
        bi0 = bc[bc.index <= d]
        for h in (20, 60, 120, 250):
            if p + 1 + h < len(idx):
                r = c.iloc[p + 1 + h] / e - 1
                b0 = bc.asof(idx[p + 1]); b1 = bc.asof(idx[p + 1 + h])
                rec[f"r{h}"] = r; rec[f"x{h}"] = r - (b1 / b0 - 1)
        rows.append(rec)
D = pd.DataFrame(rows)
pf = lambda r: r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() else np.inf
def show(lab, g):
    s = f"   {lab:<46} n={len(g):5d} trade: win {(g.trade>0).mean():4.0%} avg {g.trade.mean():+6.1%} med {g.trade.median():+6.1%} PF {pf(g.trade):4.2f} hold {g.hold.median():4.0f}d"
    for h in (60, 120, 250):
        x = g[f"x{h}"].dropna()
        s += f" | {h}d vs idx avg {x.mean():+5.1%} beat {(x>0).mean():3.0%}"
    print(s)
print(__doc__)
for per, m in (("TRAIN <2018", D.d < SPLIT), ("TEST 2018+", D.d >= SPLIT)):
    g = D[m]; print(f"== {per}")
    show("all trend BUYs", g)
    show("weekly BUY in the 4 weeks before (tradeable)", g[g.w_before28])
    show("weekly BUY within 1 week after (dual, wait)", g[g.w_after7])
    show("weekly BUY within 4 weeks after", g[g.w_after28])
    show("any weekly BUY within +-4 weeks", g[g.w_any])
    show("no weekly BUY within +-4 weeks", g[~g.w_any])
D["yr"] = D.d.dt.year
print("\nby year, test: dual(+-4w) vs not, avg trade return")
for y, g in D[D.d >= SPLIT].groupby("yr"):
    a, b = g[g.w_any], g[~g.w_any]
    print(f"   {y}: dual n={len(a):3d} {a.trade.mean():+6.1%} | single n={len(b):4d} {b.trade.mean():+6.1%}")
# --- live list from the signal log
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
sh("git fetch -q --depth 1 origin backtest-results")
log = pd.read_csv(io.StringIO(sh("git show FETCH_HEAD:live/signal_log.csv")), parse_dates=["bar_date"])
L = log[log.action.isin(["BUY", "BUY_SKIPPED"])]
T = L[L.strategy == "daily_fast_wk_state"]; W = L[L.strategy == "weekly_long_state"]
out = []
for r in T.itertuples():
    w = W[(W.ticker == r.ticker) & (W.bar_date >= r.bar_date - pd.Timedelta(days=28)) & (W.bar_date <= r.bar_date + pd.Timedelta(days=28))]
    if len(w):
        cc = adjust(st.load(r.ticker))["Close"] if st.load(r.ticker) is not None else None
        last = cc.iloc[-1] if cc is not None else np.nan
        out.append(dict(t=r.ticker[:-3], trend=r.bar_date.date(), weekly=w.bar_date.iloc[0].date(), gap=(w.bar_date.iloc[0] - r.bar_date).days,
                        price=r.price, last=round(last, 3), since=last / r.price - 1, seeded=str(r.logged_at)[:10] == "2026-10-04"))
O = pd.DataFrame(out).drop_duplicates("t", keep="last").sort_values("trend")
print("\nLIVE dual signals (trend BUY + weekly BUY within 4 weeks), return from the trend signal close to now:")
print(O.to_string(index=False, float_format=lambda v: f"{v:+.1%}" if abs(v) < 5 else f"{v:.2f}"))
print(f"\n   live dual avg {O.since.mean():+.1%}, up {(O.since>0).mean():.0%} (n={len(O)})")
